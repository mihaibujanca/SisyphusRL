"""Planar body and motor interface. All positions are in the slope frame."""

from pathlib import Path

import mujoco
import numpy as np


class Humanoid:
    substeps = 10

    def __init__(self, model=None):
        path = Path(__file__).with_name("humanoid.xml")
        if model is None:
            model = mujoco.MjModel.from_xml_path(str(path))
        self.model = model
        self.data = mujoco.MjData(model)
        self.dt = self.substeps * model.opt.timestep
        self.low, self.high = model.actuator_ctrlrange.T
        self.reset()
        self.standing_height = self.head_height
        self.standing_obs = self.observe()
        self.standing_action = 2 * (self.data.ctrl - self.low) / (self.high - self.low) - 1

    @property
    def head_height(self):
        return float(self.data.geom("head").xpos[2])

    def reset(self):
        """Straight legs, soles on the plane, torso aligned with gravity."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        pitch = np.arctan2(-m.opt.gravity[0], -m.opt.gravity[2])
        d.joint("root_pitch").qpos[0] = pitch
        for side in ("l", "r"):
            d.joint(f"ankle_{side}").qpos[0] = pitch
        mujoco.mj_kinematics(m, d)
        sole = m.geom("foot_l").size[2] - m.geom("foot_l").pos[2]
        d.joint("root_z").qpos[0] = sole - d.body("foot_l").xpos[2]
        d.ctrl[:] = d.qpos[m.jnt_qposadr[m.actuator_trnid[:, 0]]]
        mujoco.mj_forward(m, d)

    def advance(self, action):
        """Map normalized actions to absolute joint position targets in radians."""
        d = self.data
        d.ctrl[:] = self.low + (np.clip(action, -1, 1) + 1) * .5 * (self.high - self.low)
        mujoco.mj_step(self.model, d, nstep=self.substeps)
        # MuJoCo's last contact calculation precedes the final integration.
        mujoco.mj_forward(self.model, d)

    def observe(self):
        """Translation invariant state. Sin/cos keeps pitch continuous through rolls."""
        # Only the planar root and ten joints, excluding any appended objects.
        return self.observation(self.data.qpos[:13], self.data.qvel[:13])

    @staticmethod
    def observation(q, v):
        """Encode one MuJoCo state or a batch in the same joint order."""
        pitch = q[..., 2]
        root = np.stack((q[..., 1], np.sin(pitch), np.cos(pitch)), axis=-1)
        return np.concatenate((root, q[..., 3:], v), axis=-1).astype(np.float32)
