"""Measure recovery and balance separately, with no reset between them."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from .balance import make_policy, stable
from .rise import RisePolicy, fallen_side, knock_down
from .stand import StandEnv


def recover(body, plan, balance):
    """Execute the motor targets and then switch to feedback in the same scene."""
    initial = body.head_height
    x = body.data.qpos[0]
    for action in plan:
        body.advance(action)
    return finish(body, balance, initial, x, len(plan))


def finish(body, balance, initial, x, steps):
    """Apply the same four-second handoff test to any recovery controller."""
    handoff = body.head_height / body.standing_height
    balance.reset()
    holds = []
    for _ in range(round(4 / body.dt)):
        body.advance(balance.action(body.observe()))
        holds.append(stable(body.head_height / body.standing_height, *body.data.qvel[:3]))
    held = all(holds[-round(1 / body.dt):])
    return dict(start_m=initial, handoff_s=steps*body.dt, handoff_relative=handoff,
                displacement_m=body.data.qpos[0]-x, stable_final_second=held,
                recovered=handoff >= 0.95 and held)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("balance", type=Path)
    parser.add_argument("--seed", type=int, default=12000)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--fixed", action="store_true", help="Use the original floor plans")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("Use a positive episode count")
    plans = {side: np.load(args.run / f"{side}.npy") if args.fixed
             else RisePolicy(args.run / f"{side}.npz") for side in ("front", "back")}
    env = StandEnv()
    body = env.body
    policy = make_policy(body, np.load(args.balance))
    writer = csv.DictWriter(sys.stdout, ["source", "side", "seed", "impulse_Ns", "start_m",
                                         "handoff_s", "handoff_relative", "displacement_m",
                                         "stable_final_second", "recovered"])
    writer.writeheader()
    for source in ("front", "back", "push"):
        results = []
        for seed in range(args.seed, args.seed + args.episodes):
            impulse = 0
            if source == "push":
                impulse = knock_down(body, policy, seed)
                side = fallen_side(body)
                if side is None:
                    continue
            else:
                env.start = side = source
                env.reset(seed=seed)
            plan = plans[side] if args.fixed else plans[side].select(body.observe())
            row = recover(body, plan, policy)
            writer.writerow(dict(source=source, side=side, seed=seed, impulse_Ns=impulse, **row))
            results.append(row["recovered"])
        print(f"{source} recovered {sum(results)}/{len(results)} "
              f"({args.episodes} trials)", file=sys.stderr)


if __name__ == "__main__":
    main()
