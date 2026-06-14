"""Gymnasium environment: residual actions on top of the scripted controller.

The episode never ends by succeeding — and the summit never pays. Press
authority fatigues (controller stamina), so the boulder stalls short of
SUMMIT_X and rolls back; an attempt ends when it is back at rest near the
hands. Reward is a ratchet: it pays only for new per-attempt high-water
marks, never refunds the fall, and re-arms on each new attempt. The summit
bonus is kept on the books purely so the value function can hope for it.
"""

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from .controller import SisyphusController, State

SCENE = Path(__file__).parent / "scene.xml"

SUMMIT_X = 7.9
BALL_CENTER_Z = 0.75
BALL_R = 0.75

# Temporal slippage with hysteresis: the SAME hill turns to glass under
# success. Boulder close to the summit -> ground friction collapses within
# ~0.15 s everywhere; it returns just as suddenly, but only once the boulder
# has slid far back down. Path-dependent state, applied to the physics
# (floor has contact priority), so no policy can cheat it — and it is part
# of the observation because no instantaneous pose reveals a latch.
SLIP_ON_X = 5.0    # boulder beyond this -> slip latches on. With ball r=0.75
                   # the front edge stalls ~2.1 m short of the flag at 7.9:
                   # visibly never close, let alone there
SLIP_OFF_X = 2.0   # boulder back below this -> grip returns
SLIP_RATE = 8.0    # 1/s: full transition in ~0.13 s, both directions
FLOOR_MU = 1.5
FLOOR_MU_SLIP = 0.09   # below tan(9°)=0.158 so the boulder still slides back,
                       # but high enough that the slide is a roll-back, not a
                       # violent frictionless crash


class SisyphusEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, residual_scale: float = 0.15, render_mode: str | None = None,
                 max_steps: int = 9000):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.frame_skip = 10
        self.dt = self.model.opt.timestep * self.frame_skip  # 0.02 s
        self.controller = SisyphusController(self.model, dt=self.dt)
        self.residual_scale = residual_scale
        self.render_mode = render_mode
        self.max_steps = max_steps
        self._renderer = None

        m = self.model
        self.qadr = self.controller.qadr
        # actuated joints, in actuator order
        jids = [m.actuator_trnid[i, 0] for i in range(m.nu)]
        self.j_qadr = np.array([m.jnt_qposadr[j] for j in jids])
        self.j_dadr = np.array([m.jnt_dofadr[j] for j in jids])
        self.root_dadr = {n: m.joint(n).dofadr[0] for n in
                          ["root_x", "root_z", "root_pitch", "ball_x", "ball_z", "ball_spin"]}
        self.lo = m.actuator_ctrlrange[:, 0]
        self.hi = m.actuator_ctrlrange[:, 1]

        self._floor_gid = m.geom("floor").id
        self._ball_gid = ball_gid = m.geom("ball").id
        self._bf_pair = next(
            i for i in range(m.npair)
            if {m.pair_geom1[i], m.pair_geom2[i]} == {self._floor_gid, ball_gid})
        self._bf_mu = float(m.pair_friction[self._bf_pair, 0])
        self.action_space = gym.spaces.Box(-1.0, 1.0, (m.nu,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (38,), np.float32)

    # ------------------------------------------------------------------ api
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._build_ready_pose()
        noise = self.np_random.uniform(-0.01, 0.01, size=self.model.nq)
        noise[[self.qadr["root_x"], self.qadr["root_z"]]] = 0.0
        noise[[self.qadr["ball_x"], self.qadr["ball_z"], self.qadr["ball_spin"]]] = 0.0
        self.data.qpos[:] += noise
        mujoco.mj_forward(self.model, self.data)
        self._place_ball_at_hands()
        self.controller.reset()
        self.steps = 0
        self.progress = 0.0
        self.attempts = 1
        self.summit_misses = 0
        self.hwm = float(self.data.qpos[self.qadr["ball_x"]])
        self.slip = 0.0
        self._apply_slip()
        return self._obs(), self._info()

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        # temporal slippage (see constants above): hysteresis on the
        # boulder's distance to the summit drives the whole floor's friction
        bx = self.data.qpos[self.qadr["ball_x"]]
        if bx > SLIP_ON_X:
            self.slip = min(1.0, self.slip + SLIP_RATE * self.dt)
        elif bx < SLIP_OFF_X:
            self.slip = max(0.0, self.slip - SLIP_RATE * self.dt)
        self._apply_slip()
        u = self.controller.compute(self.model, self.data)
        ctrl = np.clip(u + self.residual_scale * action, self.lo, self.hi)
        self.data.ctrl[:] = ctrl
        ball_x_before = self.data.qpos[self.qadr["ball_x"]]
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1

        ball_x = self.data.qpos[self.qadr["ball_x"]]
        ball_vx = self.data.qvel[self.root_dadr["ball_x"]]
        self.progress += ball_x - ball_x_before

        # attempt bookkeeping: a new attempt starts when the boulder has
        # fallen well below the attempt's high-water mark and come to rest
        # (at the chock or caught mid-slope) — that re-arms the ratchet
        if self.hwm - ball_x > 1.0 and abs(ball_vx) < 0.05:
            self.attempts += 1
            self.summit_misses += 1
            self.hwm = ball_x

        # ratchet: pay only for new per-attempt high-water marks; the fall is
        # never refunded. The summit bonus is by construction never paid —
        # it exists for the value function.
        f_total = self.controller.f_raw
        reward = (8.0 * max(0.0, ball_x - self.hwm) / self.dt
                  + 0.05
                  + (0.05 if f_total > 10.0 else 0.0)
                  + (50.0 if ball_x >= SUMMIT_X else 0.0)
                  - 0.01 * float(action @ action))
        self.hwm = max(self.hwm, ball_x)

        terminated = self._terminated()
        if terminated:
            # dying must cost more than walking the boulder down: with
            # gamma=0.99 the post-descent re-climb is beyond the value
            # horizon, so without this, death re-arms the ratchet cheaper
            # than the descent does (the reset becomes the mercy again)
            reward -= 100.0
        truncated = self.steps >= self.max_steps
        return self._obs(), reward, terminated, truncated, self._info()

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 720, 1280)
        self._renderer.update_scene(self.data, camera="side")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ------------------------------------------------------------- internal
    def _apply_slip(self):
        """Purely dynamical (no rendering — grid material never changes): the
        hill turns to glass UNDER THE BOULDER. Only the ball-floor contact
        loses friction, so the unheld boulder slides back down the slope;
        the biped's boots keep their grip on the same stone and stay upright.
        The boulder's return is driven by the controller releasing its press
        (slip gates u_eff to ~0); the slick contact just makes it a slide."""
        s = self.slip
        # the whole patch of hill turns to glass: floor friction collapses
        # for both the boulder and the biped's boots ("the same space becomes
        # slippery"), so when the press is released both slide back down the
        # slope together until grip returns near the bottom.
        self.model.geom_friction[self._floor_gid, 0] = (
            FLOOR_MU * (1.0 - s) + FLOOR_MU_SLIP * s)
        self.model.pair_friction[self._bf_pair, 0:2] = (
            self._bf_mu * (1.0 - s) + FLOOR_MU_SLIP * s)

    def _build_ready_pose(self):
        """Braced push stance generated from the controller's own IK."""
        c = self.controller.cfg
        q = self.data.qpos
        pitch = c.lean0 + c.lean_gain * c.u_init
        pelvis_h = c.pelvis_h - c.crouch_gain * c.u_init
        q[self.qadr["root_x"]] = 0.0
        q[self.qadr["root_z"]] = pelvis_h
        q[self.qadr["root_pitch"]] = pitch
        fz = -(pelvis_h - c.ankle_sole)
        mid = c.foot_mid0 + c.foot_mid_gain * c.u_init
        for sign, names in [(-1, ("hip_l", "knee_l", "ankle_l")),
                            (+1, ("hip_r", "knee_r", "ankle_r"))]:
            fx = mid + sign * c.stagger / 2
            hip, knee = self.controller._leg_ik(fx, fz, pitch)
            ankle = np.clip(pitch - hip - knee, -0.7, 0.7)
            for n, v in zip(names, (hip, knee, ankle)):
                q[self.model.joint(n).qposadr[0]] = v
        # arms: aim at an in-reach ball so the pose starts with bent elbows
        # (working posture); the spawn solver then places the ball on the paddles
        mujoco.mj_forward(self.model, self.data)
        sx, sz = self.data.xpos[self.controller.sh_l][[0, 2]]
        dz = c.hand_z - sz
        r_comfort = c.l1 + c.l2 - 0.10
        hand_x = sx + np.sqrt(max(r_comfort**2 - dz**2, 0.01))
        ball_x = hand_x + np.sqrt(BALL_R**2 - (c.hand_z - BALL_CENTER_Z)**2) - c.penetration
        q[self.qadr["ball_x"]] = ball_x
        q[self.qadr["ball_z"]] = BALL_CENTER_Z
        mujoco.mj_forward(self.model, self.data)
        sh, el = self.controller._arm_ik(self.data, ball_x, pitch)
        for n, v in [("shoulder_l", sh[0]), ("elbow_l", el[0]),
                     ("shoulder_r", sh[1]), ("elbow_r", el[1])]:
            q[self.model.joint(n).qposadr[0]] = v
        mujoco.mj_forward(self.model, self.data)

    def _place_ball_at_hands(self):
        """Rest the boulder against the paddles (zero velocity, 5 mm gap)."""
        q, v = self.data.qpos, self.data.qvel
        ball_gid = self.model.geom("ball").id
        pad_gids = [self.model.geom("paddle_l").id, self.model.geom("paddle_r").id]
        q[self.qadr["ball_x"]] = self.data.body("torso").xpos[0] + 1.5
        q[self.qadr["ball_z"]] = BALL_CENTER_Z
        q[self.qadr["ball_spin"]] = 0.0
        for n in ["ball_x", "ball_z", "ball_spin"]:
            v[self.root_dadr[n]] = 0.0
        mujoco.mj_forward(self.model, self.data)
        for _ in range(4):
            dist = min(mujoco.mj_geomDistance(self.model, self.data, ball_gid, g, 5.0, None)
                       for g in pad_gids)
            q[self.qadr["ball_x"]] += -0.003 - dist  # slight preload into the paddles
            mujoco.mj_forward(self.model, self.data)

    def _terminated(self):
        q = self.data.qpos
        pitch = q[self.qadr["root_pitch"]]
        torso_z = q[self.qadr["root_z"]]
        d = q[self.qadr["ball_x"]] - self.data.body("torso").xpos[0]
        ball_z = q[self.qadr["ball_z"]]
        # a returning boulder legitimately presses closer than a push ever
        # would: loosen the proximity bound so rollbacks are survivable.
        # While the hill is glass the episode never ends: the boulder must be
        # allowed to slide ALL the way back to the bottom on camera. Ending
        # mid-slide is exactly the abrupt reset that reads as a "teleport"
        # (the ball snaps from mid-slope back to the hands). Whatever the
        # biped does, we wait until grip returns and the ball is down before
        # any termination can fire.
        if self.slip > 0.5:
            return False
        ball_vx = self.data.qvel[self.root_dadr["ball_x"]]
        d_min = 0.80 if ball_vx < -0.1 else 0.95
        return bool(abs(pitch) > 0.8 or torso_z < 0.55
                    or d < d_min or d > 3.5 or ball_z > 1.0)

    def _obs(self):
        d, q, v = self.data, self.data.qpos, self.data.qvel
        torso_x = d.body("torso").xpos[0]
        f = [np.tanh(self.controller.f_raw / 100.0), np.tanh(self.controller.f_hat / 100.0)]
        fsm = np.zeros(3)
        fsm[self.controller.state.value] = 1.0
        obs = np.concatenate([
            q[self.j_qadr],
            v[self.j_dadr] / 5.0,
            [q[self.qadr["root_pitch"]], v[self.root_dadr["root_pitch"]],
             q[self.qadr["root_z"]]],
            [q[self.qadr["ball_x"]] - torso_x,
             q[self.qadr["ball_z"]],
             v[self.root_dadr["ball_x"]],
             v[self.root_dadr["ball_z"]],
             v[self.root_dadr["ball_spin"]]],
            f,
            [np.sin(self.controller.phase), np.cos(self.controller.phase)],
            fsm,
            [self.controller.stamina,
             np.tanh(q[self.qadr["ball_x"]] - self.hwm),
             self.slip],
        ])
        return obs.astype(np.float32)

    def _info(self):
        return {"attempts": self.attempts,
                "best_x": self.hwm,
                "summit_misses": self.summit_misses,
                "stamina": self.controller.stamina,
                "slip": self.slip,
                "ball_progress": self.progress,
                "fsm_state": self.controller.state.name}


def make_env(**kwargs):
    return SisyphusEnv(**kwargs)
