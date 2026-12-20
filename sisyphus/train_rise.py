"""Discover an open-loop recovery from one side, with a frozen balance controller."""

import argparse
from pathlib import Path
import time

from mujoco.rollout import Rollout
import numpy as np

from .balance import make_policy, stable
from .motor_search import MotorSearch, TARGET_STEPS
from .rise import SETTLE_STEPS
from .stand import StandEnv


class Search(MotorSearch):
    def __init__(self, body, balance, pool, threads):
        super().__init__(body, pool, threads)
        self.balance = balance

    def handoff(self, states):
        """Require height at transfer and a full stable second after three seconds."""
        b = self.body
        split = 1 + b.model.nq
        passed = self.height(states) >= 0.95 * b.standing_height
        self.balance.reset()
        for t in range(round(4 / b.dt)):
            obs = b.observation(states[:, 1:split], states[:, split:])
            states = self.advance(states, self.balance.action(obs), 1)
            if t >= round(3 / b.dt):
                passed &= stable(self.height(states) / b.standing_height,
                                 *states[:, split:split+3].T)
        return passed

    def settle(self, starts, rng):
        """Find a motor target that reduces variation across different landings."""
        actions = rng.uniform(-1, 1, (64, self.body.model.nu))
        spread = []
        for batch in np.split(actions, 4):
            states = self.advance(np.tile(starts, (len(batch), 1)),
                                  batch.repeat(len(starts), axis=0), 50)
            # Ignore time and location along the slope.
            groups = states.reshape(len(batch), len(starts), -1)
            spread.extend(np.linalg.norm(np.ptp(groups[:, :, 2:], axis=1), axis=1))
        return actions[np.argmin(spread)]

    def proposals(self, start, rng):
        """Sample motor targets every 140 ms. Keep diverse directions of momentum."""
        b = self.body
        n, horizon = 512, 32
        states = np.tile(start, (n, 1))
        history = np.empty((n, horizon, b.model.nu))
        finalists, plans = [], []
        for i in range(horizon):
            actions = rng.normal(0, 0.95, (n, b.model.nu)).clip(-1, 1)
            # Include symmetric and near-neutral samples alongside unrestricted ones.
            actions[:n//2, 1::2] = actions[:n//2, ::2]
            actions[:n//8] = rng.normal(b.standing_action, 0.25, (n//8, b.model.nu)).clip(-1, 1)
            history[:, i] = actions
            states = self.advance(states, actions, TARGET_STEPS)
            h = self.height(states)
            vx, vz, omega = states[:, 1+b.model.nq:4+b.model.nq].T
            score = np.minimum(h, 1.46) - 0.035 * vx**2 - 0.01 * omega**2
            if h.max() > 1.17:
                top = np.argsort(score)[-32:]
                finalists.append(states[top])
                plans.extend(history[top, :i+1])
                if len(finalists) == 6:
                    break

            features = np.stack((np.minimum(h, 1.5), states[:, 2], vx, vz, omega, score))
            weights = rng.normal([0.4, 0.15, 0, 0.03, 0, 0.45],
                                 [0.25, 0.25, 0.16, 0.17, 0.07, 0.15], (n//8, 6))
            ranks = weights @ features + rng.gumbel(0, 0.045, (len(weights), n))
            parents = rng.choice(ranks.argmax(axis=1), size=n)
            states, history = states[parents], history[parents]
        if finalists:
            states = np.vstack(finalists)
            eligible = np.flatnonzero(self.height(states) >= 0.95 * b.standing_height)
            if len(eligible):
                for j in eligible[self.handoff(states[eligible])]:
                    yield plans[j]


def train(env, search, seed, attempts):
    start_time = time.perf_counter()
    d = env.body.data
    starts = []
    for i in range(32):
        env.reset(seed=i)
        starts.append(np.r_[d.time, d.qpos, d.qvel])
    first = search.settle(starts[:12], np.random.default_rng(seed))
    states = search.advance(np.stack(starts), np.tile(first, (len(starts), 1)), SETTLE_STEPS)
    best = 0
    winner = None
    for attempt in range(attempts):
        rng = np.random.default_rng(seed + 1 + attempt)
        for plan in search.proposals(states[0], rng):
            end = states
            for action in plan:
                end = search.advance(end, np.tile(action, (len(starts), 1)), TARGET_STEPS)
            if np.count_nonzero(search.height(end) >= 0.95 * env.body.standing_height) <= best:
                continue
            count = search.handoff(end).sum()
            if count > best:
                best = count
                winner = np.vstack((np.tile(first, (SETTLE_STEPS, 1)),
                                    plan.repeat(TARGET_STEPS, axis=0)))
                print(f"attempt {attempt+1}, {best}/{len(starts)}, "
                      f"handoff at {len(winner)*env.body.dt:.2f} s, "
                      f"elapsed {time.perf_counter()-start_time:.1f} s", flush=True)
                if best == len(starts):
                    return winner
    if winner is None:
        raise RuntimeError("No stable handoff found within search budget")
    return winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=["front", "back"])
    parser.add_argument("balance", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attempts", type=int, default=32)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.threads < 1 or args.attempts < 1:
        parser.error("Use positive thread and attempt counts")
    env = StandEnv(args.side)
    policy = make_policy(env.body, np.load(args.balance))
    with Rollout(nthread=args.threads) as pool:
        result = train(env, Search(env.body, policy, pool, args.threads), args.seed, args.attempts)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as f:
        np.save(f, result)


if __name__ == "__main__":
    main()
