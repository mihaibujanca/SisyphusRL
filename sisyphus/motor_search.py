"""Shared MuJoCo batches for the rise and push handoff searches."""

import mujoco
import numpy as np


TARGET_STEPS = 7


def pitch_origin(pitch):
    """Remove only complete turns accumulated before this landing."""
    return np.rint(pitch / (2 * np.pi)) * (2 * np.pi)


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

    def height(self, states):
        # FULLPHYSICS contains time, qpos and qvel for this model.
        offset = self.body.model.geom("head").pos[2]
        return states[:, 2] + offset * np.cos(states[:, 3])
