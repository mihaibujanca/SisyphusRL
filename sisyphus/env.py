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
    PRONE_HORIZON = 300   # steps (~6 s) cap on a curriculum get-up attempt

    def __init__(self, residual_scale: float = 0.15, render_mode: str | None = None,
                 max_steps: int = 9000, prone_start_prob: float = 0.0,
                 recovery_scale: float = 1.2, climb_ckpt: str | None = None):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.frame_skip = 10
        self.dt = self.model.opt.timestep * self.frame_skip  # 0.02 s
        self.controller = SisyphusController(self.model, dt=self.dt)
        self.residual_scale = residual_scale
        # the residual is tiny (0.15) so it can only refine the scripted climb —
        # nowhere near the authority to drive a get-up from prone. So the
        # effective scale RAMPS UP toward recovery_scale as the torso drops, giving
        # the policy near-full actuator authority to stand up when it is down,
        # while keeping the gentle nudge when upright so the climb is preserved.
        self.recovery_scale = recovery_scale
        self.prone_start_prob = prone_start_prob
        # curriculum: REAL top-slip-fall settle states — the actual distribution
        # the recovery faces after sliding down WITH the boulder — so get-up is
        # practiced densely on the right poses instead of once per long episode.
        # (recover_v9 failed in deployment because it was trained on the older
        # foot-of-hill prone captures, out of distribution for the real topple.)
        _tf = SCENE.parent / "topfall_poses.npy"
        _pp = SCENE.parent / "prone_poses.npy"
        _src = _tf if _tf.exists() else _pp
        self._prone_poses = np.load(_src) if _src.exists() else None
        # FROZEN climb policy: PPO fine-tuning of the shared policy degrades the
        # fragile climb. So we freeze a trained climber (doomed_v2) for the
        # UPRIGHT regime and let the trainable policy act only when DOWN. The two
        # are blended by the same `down` factor in step(): upright executes the
        # frozen climb (cannot degrade), down executes the trainable get-up.
        self._climb = None
        if climb_ckpt is not None:
            import torch
            from .train_ppo import Agent
            ck = torch.load(climb_ckpt, map_location="cpu", weights_only=False)
            cdim = ck["agent"]["actor_mean.0.weight"].shape[1]
            ag = Agent(cdim, self.model.nu); ag.load_state_dict(ck["agent"]); ag.eval()
            self._torch = torch
            self._climb = ag
            self._climb_dim = cdim
            self._climb_mean, self._climb_var = ck["obs_rms"][0], ck["obs_rms"][1]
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
        # hand/arm geoms — used to forbid CRAWLING: a real stand is on the feet,
        # with nothing else (paddles/forearms/knees/torso) bearing on the ground.
        self._hand_gids = {m.geom(n).id for n in
                           ("paddle_l", "paddle_r", "farm_l", "farm_r",
                            "shin_l", "shin_r")}
        self._paddle_gids = {m.geom("paddle_l").id, m.geom("paddle_r").id}
        self._ground_gids = {self._floor_gid, m.geom("hillfoot").id}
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
        # curriculum: with prone_start_prob, (re)spawn face-down at the foot of
        # the hill from a real captured fall state, so the policy practices the
        # get-up densely instead of only once per climb-and-fall. Joints get a
        # little noise so it does not memorise one pose.
        self._prone_episode = False
        if (self._prone_poses is not None
                and self.np_random.random() < self.prone_start_prob):
            pose = self._prone_poses[self.np_random.integers(len(self._prone_poses))].copy()
            pose[self.j_qadr] += self.np_random.uniform(-0.05, 0.05, size=self.j_qadr.shape)
            self.data.qpos[:] = pose
            self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
            self._prone_episode = True   # short-horizon get-up practice episode
        # latched recovery state: start FALLEN iff we spawned face-down
        self._fallen = self._prone_episode
        self._stand_steps = 0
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
        # state-dependent authority: gentle nudge (residual_scale) when upright
        # so the scripted climb is preserved; ramp toward recovery_scale as the
        # torso drops, so the policy has the authority to drive a get-up when down.
        torso_z = self.data.qpos[self.qadr["root_z"]]
        pitch_now = self.data.qpos[self.qadr["root_pitch"]]
        # LATCHED recovery state machine (hysteresis avoids flicker): once the
        # torso drops below 0.40 he is FALLEN and the policy owns the whole
        # get-up at full authority; control latches back to the frozen climber
        # only once he is genuinely standing (torso>0.68 AND near-vertical). The
        # 0.40<->0.68 band sits clear of the climb's torso floor (~0.64), so a
        # normal climb dip never hands control to the policy — the climb stays
        # frozen — yet the policy keeps authority all the way up to standing.
        # RECOVERED == back in the PUSH STANCE, not merely standing: upright, on
        # the feet only (no crawl), leaning FORWARD into the slope (positive
        # pitch — never the back-lean the strong servos can fake), and with a
        # hand on the boulder ready to push. Only then hand back to the climber.
        on_hands = self._on_hands()
        on_ball = self._hands_on_ball()
        recovered_now = (torso_z > 0.62 and 0.1 < pitch_now < 0.65
                         and not on_hands and on_ball)
        # RE-ENGAGEMENT handoff: hand control back to the frozen 0.15 climber only
        # once the trainable policy (at full recovery authority) has the boulder
        # RE-ACQUIRED AND MOVING UP — not merely standing. Measured (INV-2a/2c):
        # a stand alone hands a STALLED boulder to the 0.15 climber, which cannot
        # re-aim the scripted push from an off-spawn stance and stalls (~0/8).
        # Waiting for ball_vx>0 means the climber takes over a stone already in
        # motion at a working push config, where it actually climbs.
        ball_vx_now = self.data.qvel[self.root_dadr["ball_x"]]
        reengaged = recovered_now and ball_vx_now > 0.05
        if self._fallen:
            # require it SUSTAINED (not a momentary lunge) so the policy has the
            # boulder genuinely moving up before the climber takes over.
            self._stand_steps = self._stand_steps + 1 if reengaged else 0
            if self._stand_steps >= 5:
                self._fallen = False
                # HANDOFF: he stood up at a NEW position — re-anchor the scripted
                # controller to where he is now, so the frozen climber can engage
                # the boulder again instead of pushing at the stale spawn anchor.
                px = float(self.data.qpos[self.qadr["root_x"]])
                self.controller.reset()
                self.controller.notify_boulder(world_dx=px)
        elif torso_z < 0.40:
            self._fallen = True
            self._stand_steps = 0
        down = 1.0 if self._fallen else 0.0
        # frozen-climb blend: climbing (down=0) executes the frozen climber's
        # action; fallen (down=1) executes the trainable policy's get-up. The
        # climb is therefore immune to training degradation.
        if self._climb is not None:
            o = self._obs()
            z = np.clip((o[:self._climb_dim] - self._climb_mean)
                        / np.sqrt(self._climb_var + 1e-8), -10, 10)
            with self._torch.no_grad():
                climb_a = self._climb.actor_mean(
                    self._torch.as_tensor(z, dtype=self._torch.float32)).numpy()
            action = (1.0 - down) * climb_a + down * action
        eff_scale = self.residual_scale + down * (self.recovery_scale - self.residual_scale)
        ctrl = np.clip(u + eff_scale * action, self.lo, self.hi)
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
        # get-up reward, on POST-step state: reward height and verticality
        # ADDITIVELY (not as a product). The earlier product let him farm the
        # height term with a push-up while staying face-down; rewarding the
        # orientation (cos(pitch)) on its own — weighted higher — gives a direct
        # gradient to ROTATE upright, breaking that local optimum. Direct (not
        # potential-based) is safe: the frozen climb means the policy only ever
        # acts when down, so it cannot game this to dodge the doom.
        tz = self.data.qpos[self.qadr["root_z"]]
        pitch = self.data.qpos[self.qadr["root_pitch"]]
        upright_h = min(1.0, max(0.0, tz / 0.70))
        # PUSH-STANCE shaping: reward a torso that is tall AND leaning FORWARD
        # into the slope (Gaussian peaked at pitch~0.4, the push lean). This
        # falls off for a back-lean (the implausible pose the servos fake) and
        # for face-down, so the only paying posture is the real working stance.
        lean = float(np.exp(-((pitch - 0.40) ** 2) / 0.12))
        push_shaping = upright_h * lean
        recovered_r = (tz > 0.62 and 0.1 < pitch < 0.65
                       and not on_hands and on_ball)
        root_speed = (abs(self.data.qvel[self.root_dadr["root_z"]])
                      + abs(self.data.qvel[self.root_dadr["root_x"]]))
        crawling = self._fallen and on_hands and tz > 0.42
        backlean = self._fallen and pitch < -0.1   # leaning back: implausible
        torso_x = self.data.body("torso").xpos[0]
        near_ball = 1.0 - min(1.0, abs(ball_x - torso_x) / 1.6)
        # CONTINUOUS hands-on-boulder-while-upright reward: keeping the hands on
        # the stone while standing IS pushing (vs shoving/kicking it). It pays
        # every step it holds — but the up-progress term above dominates, so
        # pushing the boulder UP always matters more than merely touching it.
        hands_pushing = (tz > 0.55 and -0.2 < pitch < 0.8 and on_ball)
        # UP-PROGRESS pays whenever he is UPRIGHT and the boulder reaches a new
        # high-water mark — whether driven by the frozen climber (not fallen) OR
        # by the trainable policy RE-ENGAGING it during a recovery (fallen but
        # standing and pushing). Gating on tz>0.5 instead of `not fallen` keeps
        # the kick-it-up-while-prone exploit dead (a prone shove earns nothing)
        # while paying the policy to push the stalled boulder back into motion —
        # the exact behaviour the re-engagement window must learn before handoff.
        up_reward = (8.0 * max(0.0, ball_x - self.hwm) / self.dt
                     if tz > 0.5 else 0.0)
        reward = (up_reward
                  + 0.05
                  + (0.5 if hands_pushing else 0.0)
                  + 0.4 * push_shaping
                  + (0.3 * near_ball if (self._fallen and tz > 0.5 and not on_ball)
                     else 0.0)                                  # guide toward it until grabbed
                  + (1.0 if recovered_r else 0.0)               # the push stance (handoff)
                  - (0.20 if crawling else 0.0)
                  - (0.20 if backlean else 0.0)
                  - (0.03 * root_speed if self._fallen else 0.0)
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
        # short-horizon get-up curriculum: a prone-start episode ENDS when he is
        # upright (success, with a bonus) or after a few seconds (give up), so the
        # policy gets many varied get-up attempts instead of one per long episode.
        # success == the latch released (a SUSTAINED stand -> handoff to climber)
        if self._prone_episode and ((not self._fallen) or self.steps >= self.PRONE_HORIZON):
            if not self._fallen:
                reward += 5.0
            terminated = True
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
    def _on_hands(self):
        """True if any hand/forearm/shin is bearing on the ground — i.e. he is
        crawling / on all fours rather than standing on his feet."""
        d = self.data
        for ci in range(d.ncon):
            g1, g2 = d.contact[ci].geom1, d.contact[ci].geom2
            if ((g1 in self._hand_gids and g2 in self._ground_gids) or
                    (g2 in self._hand_gids and g1 in self._ground_gids)):
                return True
        return False

    def _hands_on_ball(self):
        """True if a paddle (hand) is touching the boulder — i.e. he has
        re-acquired it to push, not merely stood up near it."""
        d = self.data
        for ci in range(d.ncon):
            g1, g2 = d.contact[ci].geom1, d.contact[ci].geom2
            if ((g1 in self._paddle_gids and g2 == self._ball_gid) or
                    (g2 in self._paddle_gids and g1 == self._ball_gid)):
                return True
        return False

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
        # NO RESPAWN. A topple, a rollback, or the biped lying at the foot of
        # the hill is NOT the end — the doom is meant to cycle, never teleport.
        # The episode ends only if the body is flung clean off the world
        # (unrecoverable), which should never happen in normal play. Everything
        # else — including the biped face-down at the bottom — is a state to be
        # recovered from, not reset out of. (This is what training must learn:
        # get up where you fell and push again.)
        torso_x = self.data.body("torso").xpos[0]
        torso_z = self.data.qpos[self.qadr["root_z"]]
        return bool(torso_z < -1.0 or abs(torso_x) > 50.0)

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
