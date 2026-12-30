"""Fit the two-wave motor filter by cross-entropy search over private MuJoCo branches."""

import argparse
import json
from pathlib import Path

import mujoco as mj
from mujoco.rollout import Rollout
import numpy as np

from ..push import observation
from ..reversals import STEEP_START
from .echo import FAST, HISTORY, KNOTS, LAG, expand, features, stagger
from .world import ACTIONS, DT, STRIDE, Site, ticks


def first_landing(pool, threads, seed):
    """Until the first emission the two local histories are independent."""
    s = Site(seed, 50, 9, 0)
    s.build(pool, threads)
    for k in range(ticks(25)):
        if s.motor.tick() == "landed":
            velocity = s.body.data.qvel[13]
            return k, float(s.mass * max(0.0, min(0.0, velocity) - s.trough))
        s.tracking()
    return None


def prepare(pool, threads, seed, count):
    records = []
    data = []
    for i in range(seed, seed + 2 * count, 2):
        lead, warm = stagger(i)
        event = first_landing(pool, threads, i)
        record = dict(seed=i, lead=lead, warm=warm)
        records.append(record)
        if event is None or event[0] < lead:
            record["skip"] = "no opening landing in window"
            continue
        tick = event[0] - lead + ticks(0.3)
        record.update(tick=tick, impulse=event[1])
        site = Site(i + 1, 50, 9, 0)
        site.build(pool, threads)
        n = warm + tick - tick % STRIDE
        for _ in range(n):
            if site.motor.tick() != "elapsed":
                break
        else:
            c = site.cycle
            if c.phase == "push" and not c.attempt.rolled_back:
                d = site.body.data
                data.append(
                    (
                        np.r_[d.time, d.qpos, d.qvel],
                        c.attempt.actor.forces,
                        n,
                        tick % STRIDE,
                        event[1],
                    )
                )
                continue
        record["skip"] = "receiver outside opening push"
    if len(data) < 6:
        raise ValueError("Need at least six usable paired starts")
    return site, tuple(np.array(v) for v in zip(*data)), records


def responses(weights, impulse, strength, steps, mask_small):
    """Compute each causal convolution on a local tape for the private previews."""
    kernel = expand(weights)
    residual = np.zeros((steps // STRIDE + 2 + HISTORY, len(weights) * len(impulse), ACTIONS))
    # A pulse becomes observable at the decision following its delivery bin.
    for shift, amp in [(1, FAST), (1 + LAG // STRIDE, strength)]:
        signal = amp * impulse
        if mask_small:
            signal = np.where(abs(signal) < 8, 0, signal)
        v = features(signal)
        residual[shift : shift + HISTORY] += np.einsum("qkca,bc->kqba", kernel, v).reshape(
            HISTORY, -1, ACTIONS
        )
    return np.tanh(residual).repeat(2, axis=-1)


class Batch:
    """Short push approximation. Evaluate final policies separately on live pairs."""

    def __init__(self, pool, threads, site, data):
        self.site, self.data = site, data
        self.pool = pool
        self.workers = [mj.MjData(site.body.model) for _ in range(threads)]

    def score(self, w, ids, strength, scale, mask_small, *, endurance=False):
        steps = ticks(8.6 if endurance else 4.1)
        b = self.site.body
        a = self.site.cycle.attempt.actor
        size = len(w)
        n = size * len(ids)
        state, forces, phase, lag, impulse = [
            np.tile(x[ids], (size,) + (1,) * (x.ndim - 1)) for x in self.data
        ]
        x0 = state[:, 14].copy()
        controls = np.zeros((n, b.substeps, b.model.nu + b.model.nv))
        spec = int(mj.mjtState.mjSTATE_CTRL) | int(mj.mjtState.mjSTATE_QFRC_APPLIED)
        residual = scale * responses(w, impulse[: len(ids)], strength, steps, mask_small)
        min_z = np.full(n, 10.0)
        peak = x0.copy()
        finished = np.zeros(n, dtype=bool)
        fallen = np.zeros(n, dtype=bool)
        progress = np.zeros(n)
        for t in range(steps):
            raw = observation(state, forces)
            action = a.policy.action(a.weights, raw, (phase + t) * DT)
            targets = np.clip(action + residual[t // STRIDE], -1, 1)
            controls[:, :, :10] = (b.low + (targets + 1) * 0.5 * (b.high - b.low))[:, None, :]
            force = -impulse * ((t == lag) * FAST + (t == lag + LAG) * strength) / DT
            controls[:, :, 10] = 0.7 * force[:, None]
            controls[:, :, 23] = 0.3 * force[:, None]
            trajectory, sensors = self.pool.rollout(
                b.model, self.workers, state, controls, control_spec=spec, chunk_size=4
            )
            state = trajectory[:, -1].copy()
            forces = sensors[:, :, :6].mean(1)
            # Conservative proxy for staying up, measured below the head centre.
            min_z = np.minimum(min_z, state[:, 2] + 0.55 * np.cos(state[:, 3]))
            if endurance:
                # Stop credit at the upper hill or loss of support. A normal
                # rollback after reaching the upper hill is part of the task.
                x = state[:, 14]
                peak = np.where(finished, peak, np.maximum(peak, x))
                fallen |= ~finished & (min_z < 0.95) & (peak < STEEP_START)
                finished |= fallen | (peak >= STEEP_START)
                progress += np.where(fallen, -0.5, np.where(finished, STEEP_START - x0, x - x0))
        if endurance:
            score = (
                np.minimum(peak, STEEP_START)
                - x0
                + 1.25 * (peak >= STEEP_START)
                + 0.5 * progress / steps
                - 0.65 * fallen
            )
            return score.reshape(size, -1).mean(1)
        return ((state[:, 14] - x0) - 0.65 * (min_z < 0.95)).reshape(size, -1).mean(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, default=6000)
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--threads", type=int, default=7)
    parser.add_argument("--generations", type=int, default=42)
    parser.add_argument("--mask-small", action="store_true")
    parser.add_argument("--strength", type=float, default=0.46)
    parser.add_argument("--scale", type=float, default=0.16)
    parser.add_argument("--resume", type=Path, help="Start a fresh search at saved coefficients")
    parser.add_argument(
        "--endurance", action="store_true", help="Score longer pushes up to the upper hill"
    )
    parser.add_argument(
        "--later", type=Path, help="Directory of post-recovery samples from collect_echo"
    )
    parser.add_argument(
        "--select-every",
        type=int,
        default=0,
        help="Rescore every Nth mean across all training starts and save the best separately",
    )
    args = parser.parse_args()
    if not 0 <= args.select_every <= args.generations:
        parser.error("Choose a selection interval within the training run")
    if args.generations < 1 or not 0 < args.scale <= 1 or not 0 < args.strength <= 1:
        parser.error("Choose positive generations, and strength and scale in (0,1]")
    out = args.folder
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    rng = np.random.default_rng(args.seed if args.endurance else 615)
    with Rollout(nthread=args.threads) as pool:
        site, data, records = prepare(pool, args.threads, args.seed, args.pairs)
        opening_count = len(data[0])
        if args.later:
            with np.load(args.later / "samples.npz") as samples:
                data = tuple(np.concatenate((x, samples[f"arr_{k}"])) for k, x in enumerate(data))
            records.extend(json.loads((args.later / "starts.json").read_text()))
        (out / "starts.json").write_text(json.dumps(records, indent=2))
        sim = Batch(pool, args.threads, site, data)
        mean = np.zeros((KNOTS, 2, ACTIONS))
        sd = np.full_like(mean, 0.15)
        if args.resume:
            with np.load(args.resume) as saved:
                if saved["scale"] != args.scale or saved["strength"] != args.strength:
                    parser.error("Use matching motor limits and wave strengths")
                mean[:] = saved["weights"]
                sd.fill(0.075)
        history = []
        for gen in range(args.generations):
            ids = rng.choice(opening_count, 6, replace=False)
            if args.later:
                ids[-3:] = rng.integers(opening_count, len(data[0]), 3)
            noise = rng.normal(size=(12 if args.endurance else 20, *mean.shape))
            w = np.concatenate(
                [mean + noise * sd, mean - noise * sd, mean[None], np.zeros_like(mean)[None]]
            )
            score = sim.score(
                w, ids, args.strength, args.scale, args.mask_small, endurance=args.endurance
            )
            best = w[np.argsort(-score[:-1])[: 5 if args.endurance else 7]]
            mean = 0.25 * mean + 0.75 * best.mean(0)
            sd = np.sqrt(0.65 * sd**2 + 0.35 * best.var(0) + 0.0001)
            print(
                gen + 1,
                "Classic / current / best",
                np.round([score[-1], score[-2], max(score)], 4),
                flush=True,
            )
            history.append(mean)
            np.savez(
                out / "weights.npz",
                weights=mean,
                history=history,
                scale=args.scale,
                strength=args.strength,
                mask_small=args.mask_small,
            )

        if args.select_every:
            index = np.arange(args.select_every - 1, len(history), args.select_every)
            candidates = np.array(history)[index]
            scores = sim.score(
                candidates,
                np.arange(len(data[0])),
                args.strength,
                args.scale,
                args.mask_small,
                endurance=args.endurance,
            )
            winner = scores.argmax()
            print(
                "Generation and pooled training score",
                list(zip((index + 1).tolist(), scores.tolist())),
            )
            np.savez(
                out / "selected.npz",
                weights=candidates[winner],
                generation=index[winner] + 1,
                scale=args.scale,
                strength=args.strength,
                mask_small=args.mask_small,
                scores=scores,
            )


if __name__ == "__main__":
    main()
