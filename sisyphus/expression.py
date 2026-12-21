"""Offline contrast between two ways to recover and push from one landing."""

import argparse
import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
from mujoco.rollout import Rollout

from .cycle import Cycle
from .evaluate_falls import Trial, restore, snapshot
from .humanoid import low
from .motor_search import Sampling
from .reversals import STEEP_START

# Vary the correlation time and spread of action proposals for all joints together.
RISES = (
    Sampling(12, 12, 0.85),
    Sampling(10, 9, 0.95),
    Sampling(9, 6, 0.86),
    Sampling(7, 4, 0.85),
    Sampling(6, 2, 1.1),
    Sampling(5, 1, 1.3),
    Sampling(14, 10, 0.95),
)


@dataclass(frozen=True)
class Push:
    cadence: float
    amplitude: float
    feedback: float

    def apply(self, actor):
        """Start from Classic each time. Preserve its bias and relative joint weights."""
        actor.select("classic")
        actor.policy.frequency *= self.cadence
        actor.weights[-2:] *= self.amplitude
        actor.weights[1:-2] *= self.feedback


# A small set from a coarse sweep around Classic, including the original.
PUSHES = (
    Push(1, 1, 1),
    Push(0.7, 1, 1),
    Push(0.8, 0.9, 1),
    Push(0.7, 1.1, 0.8),
    Push(1.4, 1, 0.8),
    Push(1.3, 1.1, 0.9),
    Push(1.4, 1.1, 0.8),
)


def intensity(angles, dt):
    """RMS change in mean joint velocity over adjacent 100 ms windows, in rad/s."""
    n = round(0.1 / dt)
    if len(angles) <= 2 * n:
        raise ValueError("Need more than two velocity windows")
    v = (angles[n:] - angles[:-n]) / (n * dt)
    return float(np.sqrt(np.mean((v[n:] - v[:-n]) ** 2)))


def contrast(rows):
    """Find the largest shared change at comparable uphill speeds."""
    good = [
        i
        for i, r in enumerate(rows)
        if r["outcome"] == "ok" and min(r["rise_intensity"], r["push_intensity"]) > 0
    ]
    best, pair = 1.0, None
    for i, j in product(good, repeat=2):
        a, b = rows[i], rows[j]
        if max(a["push_s"], b["push_s"]) > 1.1 * min(a["push_s"], b["push_s"]):
            continue
        change = min(b[k] / a[k] for k in ("rise_intensity", "push_intensity"))
        if change > best:
            best, pair = change, (i, j)
    return pair


def try_pair(cycle, landing, plan, push):
    """Execute the same targets and contact dynamics as the continuous loop."""
    restore(cycle, landing)
    b, d = cycle.body, cycle.body.data
    actor = cycle.attempt.actor
    push.apply(actor)
    cycle.phase, cycle.plan, cycle.index = "rise", plan, 0
    frames = [np.r_[d.time, d.qpos, d.qvel]]
    for _ in plan:
        cycle.step()
        frames.append(np.r_[d.time, d.qpos, d.qvel])
    row = dict(rise_s=len(plan) * b.dt, rise_intensity=intensity(np.array(frames)[:, 4:14], b.dt))
    start = None
    loaded = []
    down = 0
    for _ in range(round(45 / b.dt)):
        cycle.step()
        frames.append(np.r_[d.time, d.qpos, d.qvel])
        down = down + 1 if low(b) else 0
        if down >= round(0.1 / b.dt) or cycle.phase != "push":
            return dict(row, outcome="fell"), None
        if start is None and d.qpos[13] >= STEEP_START - 2:
            start = len(frames) - 1
        if start is not None:
            loaded.append(min(actor.forces[0], actor.forces[3]) > 1)
        if d.qpos[13] >= STEEP_START:
            track = np.asarray(frames)
            if len(loaded) <= 2 * round(0.1 / b.dt):
                return dict(row, outcome="short"), None
            contact = float(np.mean(loaded))
            row.update(
                push_s=(len(loaded) - 1) * b.dt,
                push_intensity=intensity(track[start:, 4:14], b.dt),
                push_start_s=float(track[start, 0]),
                both=contact,
                upper_s=float(d.time),
                outcome="ok" if contact >= 0.7 else "contact",
            )
            return row, track[1:]
    return dict(row, outcome="timeout"), None


def compare(folder, seed, threads, pool):
    folder.mkdir()
    opening = Trial(pool, threads, seed, folder, screen=True, mass=50, handoff="hold")
    (first,) = opening.run(1)
    if first["outcome"] != "landing_only":
        return first["outcome"]
    landing = snapshot(opening)
    branch = Cycle(pool, threads, seed=seed, mass=50, handoff="hold")
    rows, tracks = [], []
    for sampling in RISES:
        # Use the same stream for each sampler. Each rise must pass the usual
        # eight-second preview under Classic before trying different pushes.
        restore(branch, landing)
        plan = branch.search.find(branch.rng, horizon=42, sampling=sampling)
        if plan is None:
            rows.append(dict(sampling=asdict(sampling), outcome="no_plan"))
            tracks.append(None)
            continue
        for push in PUSHES:
            row, track = try_pair(branch, landing, plan, push)
            rows.append(dict(sampling=asdict(sampling), push=asdict(push), **row))
            tracks.append(track)
    selected = contrast(rows)
    (folder / "comparison.json").write_text(
        json.dumps(dict(seed=seed, selected=selected, trials=rows), indent=2) + "\n"
    )
    if selected is None:
        return "no_pair"
    with np.load(folder / f"{seed}.npz") as original:
        for name, i in zip(("restrained", "frantic"), selected):
            rise = round(rows[i]["rise_s"] / branch.body.dt)
            track = tracks[i]
            phases = np.full(len(track), "push")
            phases[: rise - 1] = "rise"
            np.savez_compressed(
                folder / f"{name}.npz",
                frames=np.vstack((original["frames"], track)),
                phase=np.concatenate((original["phase"], phases)),
                start=original["start"],
                mass=50,
                slope=9,
            )
    return [rows[i] for i in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[100])
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.threads < 1 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Choose positive threads and distinct non-negative seeds")
    args.folder.mkdir(parents=True, exist_ok=False)
    with Rollout(nthread=args.threads) as pool:
        for seed in args.seeds:
            print(seed, compare(args.folder / str(seed), seed, args.threads, pool), flush=True)


if __name__ == "__main__":
    main()
