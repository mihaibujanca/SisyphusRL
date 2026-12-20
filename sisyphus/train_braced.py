"""Learn a symmetric loaded stride, keeping the usual push policy at inference."""

import argparse
from pathlib import Path

import mujoco
from mujoco.rollout import Rollout
import numpy as np

from .push import PushPolicy, palm_position, push_body, rollout
from .train_push import score, train


# Bias, positions, velocities, ball, palm forces, sinusoidal phase.
# Swap left and right limbs in the policy inputs. The phase changes sign below.
REFLECTION = [0, 1, 2, 3, 7, 8, 9, 4, 5, 6, 12, 13, 10, 11,
              14, 15, 16, 20, 21, 22, 17, 18, 19, 25, 26, 23, 24,
              27, 28, 29, 30, 31, 34, 35, 32, 33, 36, 37]


def expand(left):
    """Tie left and right feedback with a half-cycle phase offset."""
    right = left[..., REFLECTION, :].copy()
    right[..., -2:, :] *= -1
    return np.stack((left, right), axis=-1).reshape(*left.shape[:-1], 10)


def initial_weights(body, policy):
    """Start near the older braced pose, with shoulder feedback for changes in height."""
    base = np.zeros((policy.shape[0], 5))
    pose = np.array([.50, -.78, .65, 1.18, .065])
    base[0] = 2 * (pose - body.low[::2]) / (body.high - body.low)[::2] - 1 - policy.rest[::2]
    base[2, 3] = .92  # sin(pitch)
    base[1, 3] = -1.35  # root height
    return base


def brace_score(body, start, trajectory):
    """Accumulate palm load during a forward lean with long arms."""
    per_hand = -.5 * body.model.body("ball").mass[0] * body.model.opt.gravity[0]
    load = 0.
    for n, (state, forces) in enumerate(trajectory, 1):
        z, _ = palm_position(state)
        pitch = state[:, 3:4]
        elbow = state[:, 11:14:2]
        quality = np.exp(-.5 * ((z - .14) / .16)**2 - .5 * ((pitch - .40) / .23)**2
                         - .5 * (elbow / .38)**2)
        load += np.mean(np.clip(forces[:, ::3] / per_hand, 0., 1.) * quality, axis=1)
    progress = score(body, start, state, paired=True)
    return np.tanh(progress / (n * body.dt * .36)) + 1.5 * load / n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Use a positive thread count")
    args.run.mkdir(parents=True, exist_ok=False)
    body = push_body(mass=50)
    policy = PushPolicy(body, .95)
    base = initial_weights(body, policy)
    # Explore the legs more widely while retaining freedom to adjust the brace.
    scale = np.array([1., 1., 1., .055, .055])
    stages = [(90, .10, 85, .055), (160, .45, 90, .032), (260, 1., 10, .018)]
    workers = [mujoco.MjData(body.model) for _ in range(args.threads)]
    with Rollout(nthread=args.threads) as pool:
        def simulate(candidates, initial, steps):
            weights = expand(base + candidates * scale)
            trajectory = rollout(body, pool, workers, policy, weights, initial, steps)
            return brace_score(body, initial[0], trajectory)

        delta = train(args.run, simulate, np.random.default_rng(args.seed), body,
                      np.zeros_like(base), stages)
    np.savez(args.run / "policy.npz", weights=expand(base + delta * scale),
             frequency=policy.frequency)


if __name__ == "__main__":
    main()
