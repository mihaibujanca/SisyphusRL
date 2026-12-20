"""Measure repeated get-ups in continuous simulations, including re-knockdowns."""

import argparse
import csv
from pathlib import Path
import sys
import time

from mujoco.rollout import Rollout
import numpy as np

from .balance import make_policy
from .evaluate_reinforce import scenario
from .humanoid import Humanoid
from .reactive import ReactiveRise
from .recovery import RecoveryLoop, RecoverySearch
from .rise import fallen_side, knock_down
from .transfer import place, touching, transfer_body


def trial(loop, falls=2, with_object=True, record=None):
    """Score each fall within six seconds. Allow five seconds for another fall."""
    b = loop.body
    timeout = round(6 / b.dt)
    watch = round(5 / b.dt)
    last_up = start = None
    start_x = b.data.qpos[0]
    rows = []
    contact = False
    for t in range(falls * (timeout + watch) + 1):
        event = loop.step()
        if event == "down":
            start = t
            rows.append(dict(fall=len(rows)+1, down_s=t*b.dt, up_s=None, duration_s=None,
                             contact_before_fall=contact, contact_before_rise=False,
                             planned=False, displacement_m=None))
            contact = False
        if start is not None and loop.mode == "planned":
            rows[-1]["planned"] = True
        if event == "up":
            rows[-1].update(up_s=t*b.dt, duration_s=(t-start)*b.dt,
                            contact_before_rise=contact,
                            displacement_m=b.data.qpos[0]-start_x)
            last_up, start = t, None
            start_x = b.data.qpos[0]
            contact = False
        if with_object:
            contact |= touching(b)
        if record:
            record(b, t, loop.mode, event)
        if start is not None and t-start >= timeout:
            rows[-1]["contact_before_rise"] = contact
            break
        if last_up is not None and start is None:
            if len(rows) == falls or t-last_up >= watch:
                break
        elif not rows and t >= watch:
            break
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actors", type=Path)
    parser.add_argument("balance", type=Path)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=80000)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--falls", type=int, default=2)
    parser.add_argument("--policy-only", action="store_true")
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument("--no-boulder", action="store_true")
    scene.add_argument("--standing", action="store_true",
                       help="Release the boulder uphill of a standing character")
    args = parser.parse_args()
    if min(args.episodes, args.threads, args.falls) < 1:
        parser.error("Use positive episode, thread and fall counts")
    source = Humanoid()
    body = source if args.no_boulder else transfer_body()
    balance = make_policy(body, np.load(args.balance))
    agents = {side: ReactiveRise(args.actors / f"{side}.npz") for side in ("front", "back")}
    fields = ["seed", "side", "gap_m", "fall", "down_s", "up_s", "duration_s",
              "contact_before_fall", "contact_before_rise", "planned", "displacement_m"]
    writer = csv.DictWriter(sys.stdout, fields)
    writer.writeheader()
    scores = [[] for _ in range(args.falls)]
    begin = time.perf_counter()
    with Rollout(nthread=args.threads) as pool:
        search = None if args.policy_only else RecoverySearch(body, balance, pool, args.threads)
        for seed in range(args.seed, args.seed + args.episodes):
            gap = None
            if args.standing:
                source.reset()
                side = "standing"
                gap = np.random.default_rng(seed).uniform(0.25, 2.5)
            else:
                knock_down(source, balance, seed)
                side = fallen_side(source)
                if side is None:
                    continue
                if not args.no_boulder:
                    _, gap = scenario(source, side, seed, "boulder")
            if gap is not None:
                place(body, source.data, gap)
            balance.reset()
            loop = RecoveryLoop(body, agents, balance, seed, search)
            rows = trial(loop, args.falls, not args.no_boulder)
            for i, row in enumerate(rows):
                scores[i].append(row["up_s"] is not None)
                writer.writerow(dict(seed=seed, side=side, gap_m=gap, **row))
            sys.stdout.flush()
    for i, results in enumerate(scores):
        print(f"fall {i+1} {sum(results)}/{len(results)}", file=sys.stderr)
    print(f"elapsed {time.perf_counter()-begin:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
