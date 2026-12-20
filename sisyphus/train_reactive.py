"""Distill the landing and feedback policies into state-only local controllers."""

import argparse
from pathlib import Path
import time

import mujoco
import numpy as np

from .balance import make_policy
from .fit_landings import collect
from .humanoid import Humanoid
from .rise import ENTRY_STEPS, SETTLE_STEPS, RiseFeedback, RisePolicy
from .stand import StandEnv


def features(obs):
    """Scale velocities to 100 ms of motion for clustering."""
    scaled = obs.astype(float)
    scaled[..., 13:] *= 0.1
    return scaled


def gate_weights(centers):
    """Expand negative squared distances. Drop the shared input norm."""
    scaled = features(centers)
    return np.c_[2 * features(scaled), -np.sum(scaled**2, axis=1)]


def partition(obs, count):
    """Group similar states using farthest-first centers."""
    x = features(obs)
    centers = [0]
    while len(centers) < count:
        distance = np.linalg.norm(x[:, None] - x[centers], axis=2).min(axis=1)
        if distance.max() < 1e-5:
            break
        centers.append(distance.argmax())
    return np.linalg.norm(x[:, None] - x[centers], axis=2).argmin(axis=1)


def affine_heads(states, gains, targets):
    """Fit the teacher's local control laws in sine/cosine observation space."""
    obs = Humanoid.observation(np.pad(states[:, :12], ((0, 0), (1, 0))), states[:, 12:])
    # d_pitch = cos(pitch) * d_sin - sin(pitch) * d_cos.
    weights = np.empty((len(obs), 27, 10))
    weights[:, 0] = gains[:, 0]
    weights[:, 1] = np.cos(states[:, 1, None]) * gains[:, 1]
    weights[:, 2] = -np.sin(states[:, 1, None]) * gains[:, 1]
    weights[:, 3:-1] = gains[:, 2:]
    weights[:, -1] = targets - np.einsum("ni,nij->nj", obs, weights[:, :-1])
    return obs, weights


def landings(body, policy, starts):
    """Collect state/action pairs. Drop the ambiguous stationary end of the wait."""
    obs, labels, boundary = [], [], []
    d = body.data
    keep = SETTLE_STEPS * 3 // 4
    for start in starts:
        mujoco.mj_resetData(body.model, d)
        d.time, d.qpos[:], d.qvel[:] = start[0], start[1:14], start[14:]
        mujoco.mj_forward(body.model, d)
        prefix = policy.prefix(body.observe())
        if len(prefix) > SETTLE_STEPS:
            entry = 1 + np.argmin(np.linalg.norm(policy.entries - prefix[0], axis=1))
            for action in prefix[:ENTRY_STEPS]:
                obs.append(body.observe())
                labels.append(entry)
                body.advance(action)
        for action in prefix[-SETTLE_STEPS:][:keep]:
            obs.append(body.observe())
            labels.append(0)
            body.advance(action)
        boundary.append(len(obs)-1)

    # Compress redundant examples of constant commands, retaining the boundary.
    obs, labels = np.stack(obs), np.array(labels)
    x = features(obs)
    selected = []
    for label in np.unique(labels):
        remaining = np.flatnonzero(labels == label)
        while len(remaining):
            center = remaining[0]
            selected.append(center)
            remaining = remaining[np.linalg.norm(x[remaining]-x[center], axis=1) > 0.075]
    selected.extend(boundary)
    return obs[selected], labels[selected]


def distill(body, policy, teacher, starts, clusters):
    obs, labels = landings(body, policy, starts)
    centers, heads = list(obs), list(labels)
    motors = list(np.zeros((1 + len(policy.entries), 27, 10)))
    for weights, target in zip(motors, [policy.plan[0], *policy.entries]):
        weights[-1] = target

    # Compress groups of demonstrated states and their feedback gains.
    # After fitting there is no connection between successive groups.
    for i, target in enumerate(teacher.actions):
        states = teacher.reference[:, i]
        obs, w = affine_heads(states, teacher.gains[:, i].astype(float), target)
        assignment = partition(obs, clusters)
        for label in np.unique(assignment):
            use = assignment == label
            # Keep both sides of the settling/launch boundary equally dense.
            # Averaging the launch states can leave a resting body stuck.
            group = obs[use] if i == 0 else [obs[use].mean(axis=0, dtype=float)]
            centers.extend(group)
            heads.extend([len(motors)] * len(group))
            motors.append(w[use].mean(axis=0))

    # Train a separate output for giving control back to the balancer.
    d = body.data
    mujoco.mj_resetData(body.model, d)
    last = teacher.reference[0, -1]
    d.qpos[1:], d.qvel[:] = last[:12], last[12:]
    mujoco.mj_forward(body.model, d)
    body.advance(teacher.actions[-1])
    centers.append(body.observe())
    heads.append(-1)
    return dict(gate=gate_weights(np.stack(centers)), head=np.array(heads), motors=np.stack(motors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("landing", type=Path)
    parser.add_argument("feedback", type=Path)
    parser.add_argument("balance", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clusters", type=int, default=6)
    args = parser.parse_args()
    if args.clusters < 1:
        parser.error("Use a positive cluster count")
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    env = StandEnv()
    balance = make_policy(env.body, np.load(args.balance))
    for side, starts in collect(env, balance, 64).items():
        policy = RisePolicy(args.landing / f"{side}.npz")
        teacher = RiseFeedback(args.feedback / f"{side}.npz")
        data = distill(env.body, policy, teacher, starts, args.clusters)
        np.savez_compressed(args.output / f"{side}.npz", **data)
        print(f"{side} {len(data['motors'])} motor heads, elapsed {time.perf_counter()-start:.1f} s")


if __name__ == "__main__":
    main()
