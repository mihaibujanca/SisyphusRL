"""Compare state-only and timed recovery from identical full and partial falls."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

import mujoco
import numpy as np

from .balance import make_policy
from .evaluate_rise import finish
from .reactive import ReactiveRise
from .rise import RiseFeedback, RisePolicy, fallen_side, knock_down
from .stand import StandEnv


def recover(body, balance, decide, impulse=0, budget=6.0):
    """Assess one uninterrupted episode. Only the evaluator enforces the deadline."""
    force = body.data.body("torso").xfrc_applied
    initial, x = body.head_height, body.data.qpos[0]
    duration = round(0.10 / body.dt)
    steps = round(budget / body.dt)
    for t in range(steps):
        action = decide(body.observe())
        if action is None:
            steps = t
            break
        force[0] = impulse / (duration * body.dt) if t < duration else 0
        body.advance(action)
    else:
        force[0] = 0
        return dict(start_m=initial, handoff_s=None, handoff_relative=None,
                    displacement_m=body.data.qpos[0]-x, stable_final_second=False, recovered=False)
    force[0] = 0
    return finish(body, balance, initial, x, steps)


def clocked(teacher, offset, prefix=()):
    """Give the baseline its original phase, including time lost to interruptions."""
    commands = iter(prefix)
    steps = iter(range(offset, len(teacher.actions)))

    def decide(obs):
        command = next(commands, None)
        if command is not None:
            return command
        t = next(steps, None)
        return None if t is None else teacher.action(obs, t)
    return decide


def compare(body, balance, policies, seed, partial=True):
    """Branch from a knockdown and from a random point during the teacher's rise."""
    landing, teacher, student = policies
    prefix = landing.prefix(body.observe())
    saved = mujoco.MjData(body.model)

    def pair(case, offset, commands=(), impulse=0):
        mujoco.mj_copyData(saved, body.model, body.data)
        for name, decide in (("clock", clocked(teacher, offset, commands)),
                             ("state", student.action)):
            mujoco.mj_copyData(body.data, body.model, saved)
            result = recover(body, balance, decide, impulse)
            yield dict(case=case, mode=name, offset=offset, impulse_Ns=impulse, **result)
        mujoco.mj_copyData(body.data, body.model, saved)

    yield from pair("full", 0, prefix)
    if not partial:
        return
    rng = np.random.default_rng([seed, 831])
    offset = int(rng.uniform(0.2, 0.7) * len(teacher.actions))
    for action in prefix:
        body.advance(action)
    for t in range(offset):
        last = teacher.action(body.observe(), t)
        body.advance(last)
    yield from pair("midway", offset)
    yield from pair("push", offset, impulse=rng.choice([-8, 8]))
    # Simulate missed motor updates. Motion and contacts continue normally.
    missed = round(0.08 / body.dt)
    for _ in range(missed):
        body.advance(last)
    yield from pair("hold", offset + missed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("landing", type=Path)
    parser.add_argument("feedback", type=Path)
    parser.add_argument("student", type=Path)
    parser.add_argument("balance", type=Path)
    parser.add_argument("--seed", type=int, default=40000)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--sources", nargs="+", choices=["push", "front", "back"], default=["push"])
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("Use a positive episode count")
    env = StandEnv()
    body = env.body
    balance = make_policy(body, np.load(args.balance))
    policies = {side: (RisePolicy(args.landing / f"{side}.npz"),
                       RiseFeedback(args.feedback / f"{side}.npz"),
                       ReactiveRise(args.student / f"{side}.npz")) for side in ("front", "back")}
    writer = csv.DictWriter(sys.stdout, ["source", "side", "seed", "case", "mode", "offset",
                                         "impulse_Ns", "start_m", "handoff_s", "handoff_relative",
                                         "displacement_m", "stable_final_second", "recovered"])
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
            for row in compare(body, balance, policies[side], seed, partial=source == "push"):
                writer.writerow(dict(source=source, side=side, seed=seed, **row))
                counts[row["case"], row["mode"]].append(row["recovered"])
        for (case, mode), result in counts.items():
            print(f"{source} {case} {mode} {sum(result)}/{len(result)} "
                  f"({args.episodes} trials)", file=sys.stderr)


if __name__ == "__main__":
    main()
