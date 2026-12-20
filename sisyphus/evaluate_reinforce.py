"""Paired live trials of the bootstrap and RL policies on fresh knockdowns."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

import mujoco
import numpy as np

from .balance import make_policy, stable
from .disturbances import sample
from .humanoid import Humanoid
from .reactive import ReactiveRise
from .rise import fallen_side, knock_down
from .transfer import place, touching, transfer_body


KINDS = ("clean", "impact", "load", "double", "hold", "boulder")


def episode(body, actor, balance, schedule=None, record=None):
    """Run through handoff and four more seconds. Never teleport or retry."""
    d = body.data
    balance.reset()
    budget, tail = round(6 / body.dt), round(4 / body.dt)
    handoff = contact = height = None
    peak = 0.0
    x = d.qpos[0]
    passed = True
    previous = None
    for t in range(budget+tail):
        if handoff is None:
            if t == budget:
                break
            action = actor.action(body.observe())
            if action is None:
                handoff = t
                height = body.head_height / body.standing_height
        if handoff is not None:
            action = balance.action(body.observe())
        if schedule is not None and t < len(schedule.hold):
            d.xfrc_applied[:] = schedule.forces[t]
            if schedule.hold[t] and previous is not None:
                action = previous
        previous = action
        body.advance(action)
        relative = body.head_height / body.standing_height
        if schedule is None and contact is None and touching(body):
            contact = (t+1) * body.dt
        if handoff is None:
            peak = max(peak, relative)
        elif t >= handoff + tail - round(1 / body.dt):
            passed &= stable(relative, *d.qvel[:3])
        if record:
            record(body, t+1, handoff, contact)
        if handoff is not None and t+1 == handoff + tail:
            break
    d.xfrc_applied[:] = 0
    return dict(handoff_s=None if handoff is None else handoff*body.dt,
                contact_s=contact, peak_relative=peak, handoff_relative=height,
                displacement_m=d.qpos[0]-x, stable_end=bool(handoff is not None and passed),
                success=bool(handoff is not None and height >= 0.95 and passed))


def scenario(body, side, seed, kind):
    rng = np.random.default_rng([seed, 705, KINDS.index(kind)])
    if kind == "boulder":
        return None, rng.uniform(0.05, 0.65)
    last = round((2.0 if side == "front" else 4.0) / body.dt)
    return sample(body, rng, round(6/body.dt), kind, start=rng.integers(10, last)), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("trained", type=Path)
    parser.add_argument("balance", type=Path)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=60000)
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("Use a positive episode count")
    source = Humanoid()
    ball = transfer_body() if "boulder" in args.kinds else None
    balance = make_policy(source, np.load(args.balance))
    policies = {side: [ReactiveRise(path / f"{side}.npz") for path in (args.initial, args.trained)]
                for side in ("front", "back")}
    fields = ["seed", "side", "kind", "agent", "gap_m", "handoff_s", "contact_s",
              "peak_relative", "handoff_relative", "displacement_m", "stable_end", "success"]
    writer = csv.DictWriter(sys.stdout, fields)
    writer.writeheader()
    counts = defaultdict(list)
    landing = mujoco.MjData(source.model)
    for seed in range(args.seed, args.seed + args.episodes):
        knock_down(source, balance, seed)
        side = fallen_side(source)
        if side is None:
            continue
        mujoco.mj_copyData(landing, source.model, source.data)
        for kind in args.kinds:
            schedule, gap = scenario(source, side, seed, kind)
            for name, actor in zip(("initial", "rl"), policies[side]):
                if gap is None:
                    body = source
                    mujoco.mj_copyData(body.data, body.model, landing)
                else:
                    body = ball
                    place(body, landing, gap)
                row = episode(body, actor, balance, schedule)
                writer.writerow(dict(seed=seed, side=side, kind=kind, agent=name, gap_m=gap, **row))
                counts[kind, name].append(row["success"])
    for (kind, name), results in counts.items():
        print(f"{kind} {name} {sum(results)}/{len(results)}", file=sys.stderr)


if __name__ == "__main__":
    main()
