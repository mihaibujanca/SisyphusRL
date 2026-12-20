"""Test a saved feedback policy on unseen push schedules in standard MuJoCo."""

import argparse
import csv
import sys

import numpy as np

from .balance import make_policy, push_schedule, stable
from .humanoid import Humanoid


def trial(body, policy, seed, limit):
    body.reset()
    policy.reset()
    steps = round(8 / body.dt)
    events = push_schedule(body, np.random.default_rng(seed), limit, steps)
    holds = []
    minimum = 1.0
    for forces in events:
        body.data.xfrc_applied[:] = forces
        body.advance(policy.action(body.observe()))
        height = body.head_height / body.standing_height
        minimum = min(minimum, height)
        vx, vz, omega = body.data.qvel[:3]
        holds.append(stable(height, vx, vz, omega))

    return dict(limit_Ns=limit, seed=seed, min_relative_height=minimum,
                displacement_m=body.data.qpos[0], stable_final_second=all(holds[-round(1 / body.dt):]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    parser.add_argument("--limits", nargs="+", type=float, default=[5, 10, 20, 30, 40, 60])
    parser.add_argument("--seed", type=int, default=20000)
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    if args.episodes < 1 or any(x < 0 or not np.isfinite(x) for x in args.limits):
        parser.error("Use positive episode counts and finite, nonnegative impulse limits")
    body = Humanoid()
    policy = make_policy(body, np.load(args.weights))
    writer = csv.DictWriter(sys.stdout, ["limit_Ns", "seed", "min_relative_height",
                                         "displacement_m", "stable_final_second"])
    writer.writeheader()
    for limit in args.limits:
        passes = 0
        for seed in range(args.seed, args.seed + args.episodes):
            row = trial(body, policy, seed, limit)
            writer.writerow(row)
            passes += row["stable_final_second"]
        print(f"{limit:g} N s: {passes}/{args.episodes} stable", file=sys.stderr)


if __name__ == "__main__":
    main()
