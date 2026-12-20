"""Antithetic random search for uphill displacement."""

import argparse
import json
from pathlib import Path
import time

import mujoco
from mujoco.rollout import Rollout
import numpy as np

from .push import ContactAudit, PushPolicy, push_body, rollout, trial, trials


# Control steps, disturbance level, generations, parameter noise.
STAGES = [(50, 0, 60, .10), (100, .1, 80, .07), (200, .3, 80, .05),
          (400, .6, 60, .035), (500, 1., 40, .025)]

# Start by finding a sustained two-hand push, then measure every contact.
HAND_START = STAGES[:2] + [(200, .3, 60, .05)]
REFINE = [(200, .65, 50, .025), (300, 1., 40, .018), (500, 1., 25, .012)]
PRECISION = [(200, .65, 80, .035), (300, 1., 45, .022), (400, 1., 30, .012)]
ROBUST = [(125, 1., 30, .018), (125, 1., 30, .009)]


def score(body, start, state, paired):
    advance = state[:, 14] - start[..., 14]
    if paired:
        height = state[:, 2] + body.model.geom("head").pos[2] * np.cos(state[:, 3])
        return np.minimum(advance, state[:, 1] - start[..., 1]) + height - body.standing_height
    return advance


def hand_score(body, start, trajectory, audit=None, *, precision=False):
    """Reward sustained uphill force on each palm and progress of the pair."""
    m = body.model
    per_hand = -.5 * m.body("ball").mass[0] * m.opt.gravity[0]
    load = 0.
    for count, (state, forces) in enumerate(trajectory, 1):
        # Clipping separately means a brief impact cannot earn sustained credit.
        load += np.clip(forces[:, ::3] / per_hand, 0., 1.).mean(axis=1)
    progress = score(body, start, state, paired=True)
    # Saturate earlier during refinement to favor cleaner propulsion over speed.
    scale = .55 if precision else 1.
    speed = np.tanh(progress / (count * body.dt * scale))
    credit = .1 + .9 * load / count
    if precision:
        return np.where(speed > 0, speed * credit * audit.palm_share() ** 6, speed)
    if audit is not None:
        credit *= audit.palm_share() ** 2
    return np.where(speed > 0, speed * credit, speed)


def direction(noise, scores, step_size):
    """Use the best eight mirrored pairs, ranked by their better member."""
    pair = scores.reshape(2, -1)
    top = pair.max(axis=0).argsort()[-8:]
    diff = pair[0, top] - pair[1, top]
    update = np.einsum("i,ijk->jk", diff, noise[top]) / len(top)
    return step_size * update / max(pair[:, top].std(), .001)


def train(run, simulate, rng, body, weights, stages, *, multistart=False):
    pairs, trials_per_batch, rate = (16, 3, .5) if multistart else (24, 1, .45)
    begin = time.monotonic()
    for steps, level, count, sigma in stages:
        for i in range(count):
            noise = rng.normal(size=(pairs, *weights.shape))
            batch = weights + sigma * np.concatenate((noise, -noise))
            # Every candidate faces the same draws, including the perturbations.
            scores = np.mean([simulate(batch, trial(body, rng, level, steps), steps)
                              for _ in range(trials_per_batch)], axis=0)
            if i % 5 == 0 or i == count - 1:
                print(f"{time.monotonic()-begin:.1f}s {steps=} {i=} mean={scores.mean():.3f} "
                      f"best={scores.max():.3f}", flush=True)
                if not multistart:
                    np.save(run / f"policy_{steps}_{i}.npy", weights)
            weights += direction(noise, scores, rate * sigma)
    np.save(run / "final.npy", weights)
    return weights


def select(run, simulate, body, policy):
    """Rank late checkpoints on standard and disturbed 12-second trials."""
    steps = round(12 / body.dt)
    initial = trials(body, range(101000, 101017), 1., steps)
    initial[0][0], initial[1][0], _ = trial(body, np.random.default_rng(0), 0., steps)
    for kick in initial[2].values():
        kick[0] = 0.
    best = -np.inf
    for path in sorted(run.glob("*.npy")):
        if path.name.startswith(("policy_50_", "policy_100_")):
            continue
        weights = np.load(path)
        scores = simulate(weights, initial, steps)
        value = .25 * scores[0] + .75 * scores[1:].mean()
        print(path.name, f"standard={scores[0]:.3f} disturbed={scores[1:].mean():.3f} "
              f"combined={value:.3f}", flush=True)
        if value > best:
            best = value
            np.savez(run / "policy.npz", frequency=policy.frequency, weights=weights,
                     checkpoint=path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--threads", type=int, default=6)
    objective = parser.add_mutually_exclusive_group()
    objective.add_argument("--paired", action="store_true")
    objective.add_argument("--hands", action="store_true",
                           help="Combine joint progress with sustained uphill palm loads")
    parser.add_argument("--frequency", type=float, default=0.)
    args = parser.parse_args()
    if args.threads < 1 or not np.isfinite(args.frequency) or args.frequency < 0:
        parser.error("Use positive threads and a finite nonnegative frequency")
    args.run.mkdir(parents=True, exist_ok=False)
    config = dict(seed=args.seed, threads=args.threads, paired=args.paired, hands=args.hands,
                  frequency=args.frequency, stages=STAGES)
    if args.hands:
        config["stages"] = dict(warmup=HAND_START, refine=REFINE, precision=PRECISION,
                                multistart=ROBUST)
    (args.run / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    if args.hands:
        weights = run_stage(args, "warmup", HAND_START)
        weights = run_stage(args, "refine", REFINE, weights)
        weights = run_stage(args, "precision", PRECISION, weights)
        run_stage(args, "multistart", ROBUST, weights)
    else:
        run_stage(args, "displacement", STAGES)


def run_stage(args, name, stages, weights=None):
    """Keep policy inputs fixed. Full-body force measurements only affect scoring."""
    multistart = name == "multistart"
    run = args.run
    if name in ("warmup", "refine", "precision"):
        run = run / name
        run.mkdir()
    audit = name in ("refine", "precision", "multistart")
    body = push_body(audit=audit)
    policy = PushPolicy(body, args.frequency)
    if weights is None:
        weights = np.zeros(policy.shape)
    workers = [mujoco.MjData(body.model) for _ in range(args.threads)]
    with Rollout(nthread=args.threads) as pool:
        def simulate(candidates, initial, steps):
            batch = len(candidates) if candidates.ndim == 3 else len(initial[0])
            measure = ContactAudit(body.model, batch) if audit else None
            trajectory = rollout(body, pool, workers, policy, candidates, initial, steps,
                                 measure=measure)
            if args.hands:
                return hand_score(body, initial[0], trajectory, measure, precision=name == "precision")
            for end, _ in trajectory:
                pass
            return score(body, initial[0], end, args.paired)

        rng = np.random.default_rng(args.seed + 29 if multistart else args.seed)
        weights = train(run, simulate, rng, body, weights, stages, multistart=multistart)
        if name == "warmup":
            return weights
        if multistart:
            np.savez(run / "policy.npz", frequency=policy.frequency, weights=weights,
                     checkpoint="final.npy")
        else:
            select(run, simulate, body, policy)
        with np.load(run / "policy.npz") as saved:
            return saved["weights"]


if __name__ == "__main__":
    main()
