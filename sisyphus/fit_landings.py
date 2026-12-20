"""Reuse a discovered rise from landings produced by the frozen balancer."""

import argparse
from pathlib import Path

from mujoco.rollout import Rollout
import numpy as np

from .balance import make_policy
from .rise import ENTRY_STEPS, fallen_side, knock_down
from .stand import StandEnv
from .train_rise import Search


def collect(env, policy, count):
    b = env.body
    d = b.data
    starts = {"front": [], "back": []}
    for side in starts:
        env.start = side
        for i in range(16):
            env.reset(seed=i)
            starts[side].append(np.r_[d.time, d.qpos, d.qvel])
    for i in range(10*count):
        knock_down(b, policy, i)
        side = fallen_side(b)
        if side and len(starts[side]) < count + 16:
            starts[side].append(np.r_[d.time, d.qpos, d.qvel])
        if min(map(len, starts.values())) == count + 16:
            return starts
    raise RuntimeError("Too few knockdowns to fit both sides")


def succeeds(search, states, plan):
    # Batch consecutive identical targets to reduce Python calls.
    edges = np.flatnonzero(np.any(np.diff(plan, axis=0), axis=1)) + 1
    for block in np.split(plan, edges):
        states = search.advance(states, np.tile(block[0], (len(states), 1)), len(block))
    ok = search.height(states) >= 0.95 * search.body.standing_height
    if ok.any():
        ok[ok] = search.handoff(states[ok])
    return ok


def fit(search, starts, plan, seed):
    """Learn a small set of initial targets that cover different landing states."""
    b = search.body
    split = 1 + b.model.nq
    obs = b.observation(starts[:, 1:split], starts[:, split:])
    labels = np.where(succeeds(search, starts, plan), 0, -1)
    rng = np.random.default_rng(seed)
    entries = []
    for _ in range(8):
        pending = np.flatnonzero(labels < 0)
        if not len(pending):
            break
        actions = rng.uniform(-1, 1, (8, b.model.nu))
        states = search.advance(np.tile(starts[pending], (len(actions), 1)),
                                actions.repeat(len(pending), axis=0), ENTRY_STEPS)
        ok = succeeds(search, states, plan).reshape(len(actions), -1)
        while ok.any():
            best = ok.sum(axis=1).argmax()
            entries.append(actions[best])
            covered = np.flatnonzero(ok[best])
            labels[pending[covered]] = len(entries)
            ok[:, covered] = False
    solved = labels >= 0
    print(f"{solved.sum()}/{len(starts)} training falls, {len(entries)} extra targets", flush=True)
    if not solved.any():
        raise RuntimeError("No recoverable states")
    return dict(plan=plan, obs=obs[solved], entries=np.array(entries), labels=labels[solved])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("balance", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Use a positive thread count")
    env = StandEnv()
    policy = make_policy(env.body, np.load(args.balance))
    starts = collect(env, policy, 64)
    with Rollout(nthread=args.threads) as pool:
        search = Search(env.body, policy, pool, args.threads)
        for side in starts:
            plan = np.load(args.run / f"{side}.npy")
            data = fit(search, np.stack(starts[side]), plan, args.seed)
            with (args.run / f"{side}.npz").open("xb") as f:
                np.savez(f, **data)


if __name__ == "__main__":
    main()
