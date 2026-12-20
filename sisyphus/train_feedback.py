"""Fit time-varying feedback around successful get-ups using local dynamics."""

import argparse
from pathlib import Path
import time

from mujoco.rollout import Rollout
import numpy as np

from .balance import make_policy
from .fit_landings import collect
from .rise import ENTRY_STEPS, SETTLE_STEPS, RisePolicy
from .stand import StandEnv
from .train_rise import TARGET_STEPS, Search


def settled_states(search, policy, starts):
    """Reuse the original landing selection and settling phase unchanged."""
    b = search.body
    split = 1 + b.model.nq
    obs = b.observation(starts[:, 1:split], starts[:, split:])
    plans = [policy.select(o) for o in obs]
    extra = np.array([len(p) > len(policy.plan) for p in plans])
    states = starts.copy()
    if extra.any():
        targets = np.stack([p[0] for p, use in zip(plans, extra) if use])
        states[extra] = search.advance(states[extra], targets, ENTRY_STEPS)
    return search.advance(states, np.tile(policy.plan[0], (len(states), 1)), SETTLE_STEPS)


def demonstrations(search, states, actions):
    """Record pre-action states. Reject any trial that fails the frozen handoff."""
    traces = []
    for action in actions:
        traces.append(states)
        states = search.advance(states, np.tile(action, (len(states), 1)), 1)
    traces.append(states)
    passed = search.handoff(states)
    if not passed.any():
        raise RuntimeError("No successful demonstrations for these starts")
    return np.stack(traces, axis=1)[passed]


def local_models(search, trace, actions, seed):
    """Regress the next-state error on small state and applied action deviations.

    FULLPHYSICS for the planar body is time, 13 positions and 13 velocities.
    Drop time and absolute distance along the slope. Pitch differences are local.
    """
    rng = np.random.default_rng(seed)
    n = 160
    scale = np.r_[0.4, 0.7, np.ones(10), 5, 5, 8, 15*np.ones(10)]
    models = []
    for t, action in enumerate(actions):
        states = np.tile(trace[t], (n, 1))
        states[:, 2:] += rng.normal(size=(n, 25)) * scale * 0.0003
        targets = np.clip(action + rng.normal(size=(n, 10)) * 0.0012, -1, 1)
        end = search.advance(states, targets, 1)
        inputs = np.c_[states[:, 2:] - trace[t, 2:], targets - action]
        outputs = end[:, 2:] - trace[t+1, 2:]
        model = np.linalg.lstsq(inputs, outputs, rcond=None)[0].T
        models.append((model[:, :25], model[:, 25:]))
    return models


def gains(models):
    """Finite-horizon LQR. Penalize tracking error and changes to motor targets."""
    # Pelvis height, pitch, joint angles, root velocities and joint velocities.
    q = np.diag(np.r_[10, 4, np.full(10, 0.25), 0.25, 0.25, 0.05, np.full(10, 0.0025)])
    r = 0.01 * np.eye(10)
    p = 15 * q
    result = []
    for a, b in reversed(models):
        k = -np.linalg.solve(b.T @ p @ b + r, b.T @ p @ a)
        p = q + a.T @ p @ (a + b @ k)
        p = (p + p.T) / 2
        result.append(k.T)
    return np.array(result[::-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory with the two landing policies")
    parser.add_argument("balance", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--back-proposal", type=int, help="Seed for an alternative face-up demo")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Use a positive thread count")
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    env = StandEnv()
    balance = make_policy(env.body, np.load(args.balance))
    starts = collect(env, balance, 64)
    with Rollout(nthread=args.threads) as pool:
        search = Search(env.body, balance, pool, args.threads)
        for side in starts:
            policy = RisePolicy(args.run / f"{side}.npz")
            states = settled_states(search, policy, np.stack(starts[side]))
            actions = policy.plan[SETTLE_STEPS:]
            if side == "back" and args.back_proposal is not None:
                rng = np.random.default_rng(args.back_proposal)
                plan = next(search.proposals(states[0], rng), None)
                if plan is None:
                    raise RuntimeError("This proposal seed produced no stable get-up")
                actions = plan.repeat(TARGET_STEPS, axis=0)
            traces = demonstrations(search, states, actions)
            print(f"{side} fitting {len(traces)}/{len(states)} successful demonstrations", flush=True)
            matrices = [gains(local_models(search, tr, actions, args.seed)) for tr in traces]
            np.savez(args.output / f"{side}.npz", actions=actions,
                     reference=traces[:, :-1, 2:], gains=np.asarray(matrices, dtype=np.float32))
            print(f"{side} {len(actions)} steps, elapsed {time.perf_counter()-start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
