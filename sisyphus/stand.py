"""One task with different starting distributions. Falls never terminate an episode."""

import gymnasium as gym
import mujoco
import numpy as np

from .humanoid import Humanoid

STARTS = ("balance", "front", "back")


class StandEnv(gym.Env):
    def __init__(self, start="mixed", seconds=8.0):
        if start not in (*STARTS, "mixed"):
            raise ValueError(f"Unknown starting distribution: {start}")
        self.start = start
        self.body = Humanoid()
        self.horizon = round(seconds / self.body.dt)
        if self.horizon < 1:
            raise ValueError("Episode must last at least one control step")
        self.action_space = gym.spaces.Box(-1, 1, (self.body.model.nu,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, self.body.observe().shape, np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.body.reset()
        m, d = self.body.model, self.body.data
        start = str(rng.choice(STARTS)) if self.start == "mixed" else self.start
        if start == "balance":
            d.joint("root_pitch").qvel[0] = rng.uniform(-0.5, 0.5)
        else:
            # Let gravity and contacts generate the fall. Vary limb configuration
            # after impact so translation-invariant observations vary across seeds.
            direction = 1 if start == "front" else -1
            d.joint("root_pitch").qvel[0] = direction * rng.uniform(2, 3)
            mujoco.mj_step(m, d, nstep=round(1.8 / m.opt.timestep))
            for side in ("l", "r"):
                d.actuator(f"shoulder_{side}").ctrl[0] = rng.uniform(-0.6, 0.6)
                d.actuator(f"knee_{side}").ctrl[0] = rng.uniform(-0.6, 0)
            mujoco.mj_step(m, d, nstep=round(0.5 / m.opt.timestep))
        mujoco.mj_forward(m, d)
        self.steps = 0
        return self.body.observe(), {"start": start}

    def step(self, action):
        self.body.advance(action)
        self.steps += 1
        height = self.body.head_height / self.body.standing_height
        reward = float(np.clip(height, 0, 1))
        return self.body.observe(), reward, False, self.steps >= self.horizon, {
            "relative_height": height,
        }
