"""Pair recovery controllers on identical landings and in-motion disturbances."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

import mujoco
import numpy as np

from .balance import make_policy
from .evaluate_rise import finish
from .rise import SETTLE_STEPS, RiseFeedback, RisePolicy, fallen_side, knock_down
from .stand import StandEnv


def disturbance(seed, steps, dt):
    """A signed torso impulse at a random fraction of the active rise."""
    rng = np.random.default_rng([seed, 913])
    duration = round(0.1 / dt)
    start = rng.integers(0, steps - duration + 1)
    return int(start), duration, rng.choice([-1, 1])


def attempt(body, balance, actions, tracker, seed, impulse, initial, x, prefix_steps):
    start, duration, direction = disturbance(seed, len(actions), body.dt)
    force = body.data.body("torso").xfrc_applied
    total_change = 0.0
    for t, nominal in enumerate(actions):
        active = start <= t < start + duration
        force[0] = direction * impulse / (duration * body.dt) if active else 0
        action = tracker.action(body.observe(), t) if tracker else nominal
        total_change += np.mean(np.abs(action - nominal))
        body.advance(action)
    force[0] = 0
    result = finish(body, balance, initial, x, prefix_steps + len(actions))
    return dict(result, push_step=start, signed_Ns=direction*impulse,
                mean_correction=total_change/len(actions))


def paired(body, balance, policy, tracker, seed, impulses):
    """Branch at the end of the shared prefix. Each branch runs through balance."""
    initial = body.head_height
    x = body.data.qpos[0]
    prefix = policy.prefix(body.observe())
    for action in prefix:
        body.advance(action)
    saved = mujoco.MjData(body.model)
    mujoco.mj_copyData(saved, body.model, body.data)
    original = policy.plan[SETTLE_STEPS:]
    for impulse in impulses:
        baseline = None
        for mode, actions, feedback in (("original", original, None),
                                        ("replay", tracker.actions, None),
                                        ("feedback", tracker.actions, tracker)):
            if mode == "replay" and np.array_equal(actions, original):
                yield dict(mode=mode, **baseline)
                continue
            mujoco.mj_copyData(body.data, body.model, saved)
            row = attempt(body, balance, actions, feedback, seed, impulse, initial, x, len(prefix))
            if mode == "original":
                baseline = row
            yield dict(mode=mode, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("balance", type=Path)
    parser.add_argument("feedback", type=Path)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=25000)
    parser.add_argument("--sources", nargs="+", choices=["push", "front", "back"], default=["push"])
    parser.add_argument("--impulses", nargs="+", type=float, default=[0, 8])
    args = parser.parse_args()
    if args.episodes < 1 or any(x < 0 or not np.isfinite(x) for x in args.impulses):
        parser.error("Use positive episode counts and finite nonnegative impulses")
    env = StandEnv()
    body = env.body
    balance = make_policy(body, np.load(args.balance))
    policies = {side: (RisePolicy(args.run / f"{side}.npz"), RiseFeedback(args.feedback / f"{side}.npz"))
                for side in ("front", "back")}
    writer = csv.DictWriter(sys.stdout, ["source", "side", "seed", "mode", "push_step", "signed_Ns",
                                         "start_m", "handoff_s", "handoff_relative", "displacement_m",
                                         "stable_final_second", "recovered", "mean_correction"])
    writer.writeheader()
    for source in args.sources:
        counts = defaultdict(list)
        for seed in range(args.seed, args.seed + args.episodes):
            if source == "push":
                knock_down(body, balance, seed)
                side = fallen_side(body)
                if side is None:
                    continue
            else:
                env.start = side = source
                env.reset(seed=seed)
            for row in paired(body, balance, *policies[side], seed, args.impulses):
                writer.writerow(dict(source=source, side=side, seed=seed, **row))
                counts[abs(row["signed_Ns"]), row["mode"]].append(row["recovered"])
        for (limit, mode), result in counts.items():
            print(f"{source} {limit:g} N s {mode} {sum(result)}/{len(result)} "
                  f"({args.episodes} trials)", file=sys.stderr)


if __name__ == "__main__":
    main()
