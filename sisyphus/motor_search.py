"""Shared MuJoCo batches for the rise and push handoff searches."""

from dataclasses import dataclass

import mujoco
import numpy as np


TARGET_STEPS = 7


def pitch_origin(pitch):
    """Remove only complete turns accumulated before this landing."""
    return np.rint(pitch / (2 * np.pi)) * (2 * np.pi)


@dataclass(frozen=True)
class Sampling:
    """Distribution of motor proposals, independent of how we score a motion."""

    steps: int
    ramp: int
    noise: float

    def __post_init__(self):
        if not 1 <= self.ramp <= self.steps or not np.isfinite(self.noise) or self.noise < 0:
            raise ValueError("Choose a positive ramp within the interval and non-negative noise")

    def interpolate(self, previous, targets):
        fraction = np.arange(1, self.steps + 1) / self.ramp
        return (
            previous[:, None, :]
            + np.minimum(fraction, 1)[None, :, None] * (targets - previous)[:, None, :]
        )


class MotorSearch:
    """Branch from simulated states. No forces or changes to the body."""

    def __init__(self, body, pool, threads):
        self.body = body
        self.pool = pool
        self.workers = [mujoco.MjData(body.model) for _ in range(threads)]

    def advance(self, states, actions, steps):
        b = self.body
        targets = b.low + (actions + 1) * 0.5 * (b.high - b.low)
        inputs = np.repeat(targets[:, None, :], b.substeps * steps, axis=1)
        path, _ = self.pool.rollout(b.model, self.workers, states, inputs)
        return path[:, -1].copy()

    def advance_sequence(self, states, actions):
        b = self.body
        targets = b.low + (actions + 1) * 0.5 * (b.high - b.low)
        path, _ = self.pool.rollout(
            b.model, self.workers, states, targets.repeat(b.substeps, axis=1)
        )
        return path[:, -1].copy()

    def height(self, states):
        # FULLPHYSICS contains time, qpos and qvel for this model.
        offset = self.body.model.geom("head").pos[2]
        return states[:, 2] + offset * np.cos(states[:, 3])
