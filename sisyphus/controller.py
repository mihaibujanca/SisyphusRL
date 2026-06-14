"""Scripted Sisyphus controller.

Architecture (reasoned from push mechanics, see PHYSICS.md):
  - The body is a strut: feet planted BEHIND the pelvis, hands on the boulder.
    Gravity tips the strut onto the ball; the ball's reaction closes the loop.
  - Push force authority comes from stance geometry (how far the feet trail
    the pelvis) with torso lean as trim. A PI loop on measured hand force
    drives one scalar u in [0, 1] that maps to both.
  - Feet are WORLD-ANCHORED. Stance foot targets never drag. A quick
    (~0.3 s) catch-up step of one foot is triggered by events: the pelvis
    advancing past a gap threshold. No step timing to tune; if the ball
    does not move, the feet do not move. Stagger (left rear / right front)
    is preserved; legs never cross.
  - Torso pitch (unactuated root) is stabilized by hip-target offsets:
    the PD reaction torque on the torso rights it (SIMBICON-style), applied
    to stance legs only, clamped.
  - Arms track the boulder surface by 2-link IK at hand_z, slightly above
    ball center: the contact normal then presses the ball DOWN, so the ball
    cannot ride over the hands.

Sign conventions (verified against FK):
  root_pitch: about +y, positive = lean uphill (+x).
  Limb hinges: about -y, positive = swing distal link toward +x.
  World forward angle of a limb = sum(joint angles) - root_pitch.
  Ankle: positive = toes up. Toes point +x.
"""

from dataclasses import dataclass
import enum

import mujoco
import numpy as np


class State(enum.Enum):
    PUSH = 0
    RECOVER = 1
    REACH = 2  # boulder out of hand reach: low lean, keep stepping toward it


@dataclass
class CTRL:
    # Geometry
    ball_r: float = 0.75
    ball_center_z: float = 0.75
    hand_z: float = 0.85          # near center height: max uphill force component
                                  # and best lever (F = W*dCoM/z_hand), still
                                  # above center (anti ride-over)
    penetration: float = 0.015
    l1: float = 0.28              # upper arm
    l2: float = 0.27              # forearm pivot -> paddle center
    leg_l1: float = 0.40
    leg_l2: float = 0.40
    ankle_sole: float = 0.045
    ankle_range: float = 0.7

    # Stance / posture
    pelvis_h: float = 0.80
    crouch_gain: float = 0.10     # pelvis drop at u = 1: frees horizontal leg reach
    stagger: float = 0.30         # rear-to-front foot spacing
    foot_mid0: float = -0.10      # stance center rel pelvis at u = 0
    foot_mid_gain: float = -0.16  # ... plus this * u (PI output)
    lean0: float = 0.20           # pitch target at u = 0
    lean_gain: float = 0.25       # ... plus this * u
    ankle_cop_gain: float = 0.0   # heel CoP comes from foot geometry, not toes-up
                                  # commands (those rock the foot on its heel edge
                                  # and ratchet it downhill)
    lean_reach: float = 0.12      # pitch target when not in contact
    recover_crouch: float = 0.06  # extra pelvis drop in RECOVER

    # Force PI (drives u in [0, 1])
    f_des: float = 70.0           # N; 38 kg ball: hold 58 N, breakaway 64 N
    ki_u: float = 0.4             # 1/s per 100 N error
    kp_u: float = 0.05            # per 100 N error
    u_init: float = 0.5
    ema_alpha: float = 0.2
    contact_lost_t: float = 0.5   # s without force -> REACH

    # Fatigue: press authority decays under sustained effort and recovers at
    # rest. Slippage is THE doom; fatigue is barely-there texture so the
    # cycle is never a stamina stall — the boulder must always SLIP back,
    # not hang on a tired body.
    stamina_drain: float = 0.005   # 1/s at full press
    stamina_rec: float = 0.10     # 1/s at rest
    stamina_floor: float = 0.25   # residual authority when exhausted

    # Slippage sense: mirrors the env's TEMPORAL hysteresis (env.py mutates
    # the floor friction; these constants must match SLIP_ON_X/SLIP_OFF_X/
    # SLIP_RATE there). When the world is glass the body stops pretending
    # it can press, and gives the descent the right of way.
    slip_x_on: float = 5.0
    slip_x_off: float = 2.0
    slip_rate: float = 8.0        # 1/s, both directions
    slip_floor: float = 0.15      # press authority retained at full slip
    stall_x: float = 4.5          # above this, a stall is unrecoverable by
                                  # construction (the slick band): escort
                                  # immediately instead of waiting for the
                                  # rollback to build closing speed

    # Stepping (event-driven): a foot steps when its gap to the pelvis exceeds
    # its commanded rest gap by step_margin, i.e. only on actual progress.
    step_margin: float = 0.06
    pursuit_elbow: float = 0.25   # arms this straight while pushing -> step;
                                  # ties stepping to actual ball motion (self-limiting)
    min_spacing: float = 0.08     # feet never closer than this (no crossing)
    step_len: float = 0.12        # shuffle: short strides keep the strut loaded;
                                  # long strides open a multi-second weak window
                                  # and the boulder rolls back through it
    swing_t: float = 0.30         # s
    step_lift: float = 0.06       # m
    min_stance_t: float = 0.5     # s between steps
    front_to_ball_min: float = 0.95  # m; front anchor keeps this far behind the
                                     # ball center. Ball-referenced step bound:
                                     # cannot run away, cannot deadlock
    # Catch step: at high lean the CoM is outside the feet; if the ball yields,
    # only an immediate forward step can catch the fall (ankles cannot)
    catch_pitch_err: float = 0.12
    catch_step_len: float = 0.18
    catch_swing_t: float = 0.20
    pelvis_slew: float = 0.35     # m/s pelvis command rate
    yield_band: float = 0.10      # m; RECOVER slipping clutch: max uphill
                                  # pelvis-servo offset against a shove —
                                  # bounded braking instead of a rigid pull
                                  # (topples) or zero stiffness (collapses)

    # Stabilization
    k_pitch_p: float = 1.5
    k_pitch_d: float = 0.5
    pitch_off_clamp: float = 0.35
    k_ankle_p: float = 0.5
    k_ankle_d: float = 0.2

    # FSM
    rollback_vel: float = -0.30
    force_panic: float = 600.0
    recover_hold: float = 0.3
    reach_d: float = 1.75         # d beyond which hands cannot touch the ball

    # Target smoothing
    slew: float = 4.0             # rad/s


class SisyphusController:
    """10 absolute PD targets at 50 Hz.

    Actuator order: hip_l, hip_r, knee_l, knee_r, ankle_l, ankle_r,
                    shoulder_l, shoulder_r, elbow_l, elbow_r
    """

    def __init__(self, model: mujoco.MjModel, dt: float = 0.02, cfg: CTRL | None = None):
        self.cfg = cfg or CTRL()
        self.dt = dt
        self.qadr = {n: model.joint(n).qposadr[0] for n in
                     ["root_x", "root_z", "root_pitch", "ball_x", "ball_z", "ball_spin"]}
        self.dadr = {n: model.joint(n).dofadr[0] for n in
                     ["root_pitch", "ball_x", "root_x"]}
        self.sh_l = model.body("uarm_l").id
        self.sh_r = model.body("uarm_r").id
        self.foot_l = model.body("foot_l").id
        self.foot_r = model.body("foot_r").id
        jids = [model.actuator_trnid[i, 0] for i in range(model.nu)]
        self.act_qadr = np.array([model.jnt_qposadr[j] for j in jids])
        self.ball_gid = model.geom("ball").id
        ball_bid = model.body("ball").id
        self.biped_gids = {g for g in range(model.ngeom)
                           if model.geom_bodyid[g] not in (0, ball_bid)}
        self.ctrlrange = model.actuator_ctrlrange.copy()
        self.reset()

    # ------------------------------------------------------------ lifecycle
    def reset(self):
        c = self.cfg
        self.state = State.PUSH
        self.t = 0.0
        self.u = c.u_init
        self.stamina = 1.0
        self.slip = 0.0
        self.f_raw = 0.0
        self.f_hat = 0.0
        self.no_contact_t = 0.0
        self.calm_time = 0.0
        self.prev_u = None
        self.phase = 0.0  # kept for the env observation; advances on steps
        # world foot anchors: left rear, right front (matches reset pose)
        mid = c.foot_mid0 + c.foot_mid_gain * self.u
        self.anchor = np.array([mid - c.stagger / 2, mid + c.stagger / 2])
        self.pelvis_des = 0.0
        self.swing_leg = -1           # -1 = both planted
        self.swing_s = 0.0            # swing progress 0..1
        self.swing_from = 0.0
        self.swing_to = 0.0
        self.stance_t = 1e9

    def notify_boulder(self, world_dx: float = 0.0):
        """Called after the gauge re-center: shift world anchors accordingly."""
        self.anchor += world_dx
        self.pelvis_des += world_dx
        if self.swing_leg >= 0:
            self.swing_from += world_dx
            self.swing_to += world_dx
        self.state = State.PUSH

    # -------------------------------------------------------------- control
    def compute(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        c = self.cfg
        q, v = data.qpos, data.qvel
        pelvis_x = q[self.qadr["root_x"]]
        pelvis_z = q[self.qadr["root_z"]]
        pitch = q[self.qadr["root_pitch"]]
        pitch_vel = v[self.dadr["root_pitch"]]
        ball_x = q[self.qadr["ball_x"]]
        ball_vx = v[self.dadr["ball_x"]]
        d = ball_x - pelvis_x

        self.t += self.dt
        self._measure_force(model, data)
        doomed = self._doomed(ball_x)
        self._fsm(d, ball_vx, doomed)

        # --- force PI -> u -> stance geometry + lean ---
        if self.state == State.PUSH:
            e = (c.f_des - self.f_hat) / 100.0
            self.u = float(np.clip(self.u + c.ki_u * e * self.dt, 0.0, 1.0))
        elif self.state == State.REACH:
            # the ball ran; stop pressing on air, get upright, chase
            self.u += (0.3 - self.u) * min(1.0, 2.0 * self.dt)
        # fatigue gates the single scalar pathway: the PI keeps demanding,
        # the body stops delivering (RECOVER demands a full brace)
        u_dem = 1.0 if self.state == State.RECOVER else self.u
        self.stamina = float(np.clip(
            self.stamina + self.dt * (c.stamina_rec * (1.0 - u_dem)
                                      - c.stamina_drain * u_dem), 0.0, 1.0))
        # hysteretic slick zone near the summit: sudden on, sudden off
        if ball_x > c.slip_x_on:
            self.slip = min(1.0, self.slip + c.slip_rate * self.dt)
        elif ball_x < c.slip_x_off:
            self.slip = max(0.0, self.slip - c.slip_rate * self.dt)
        u_eff = (u_dem
                 * (c.stamina_floor + (1.0 - c.stamina_floor) * self.stamina)
                 * (1.0 - (1.0 - c.slip_floor) * self.slip))
        if self.slip > 0.5:
            # the hill is glass under the boulder: pressing is futile (the
            # ball just slides) and dangerous (lurching after an unholdable
            # ball collapses the stance). Let go completely — zero press,
            # stand up straight on the grippy stone, and let it go.
            u_eff = 0.0
        # slip gates the BASELINE lean too: lean0 alone holds ~40+ N via the
        # strut geometry, which would pin the ball mid-slope despite "slipping"
        lean0_eff = c.lean_reach + (c.lean0 - c.lean_reach) * (1.0 - self.slip)
        pitch_t = (c.lean_reach if self.state == State.REACH
                   else lean0_eff + c.lean_gain * u_eff)
        # boulder slipping away: stop chasing it. Brace firmly UPHILL (toward
        # the descending ball) — keeps the CoM over the feet against the
        # body's own backward-toppling tendency on the slope, and meets the
        # ball's slide rather than getting bowled over backward.
        ski = self.slip > 0.5
        if ski:
            pitch_t = 0.30
        pitch_err = pitch - pitch_t

        # --- stepping ---
        pelvis_h = (c.pelvis_h - c.crouch_gain * u_eff
                    - (c.recover_crouch if self.state == State.RECOVER else 0.0))
        if ski:
            # give way before the descending boulder: keep stepping the feet
            # down-slope so the biped is never a wall the ball jams against.
            # The uphill foot lifts and lands downhill of the other, marching
            # the pair down ahead of the ball.
            front = int(np.argmax(self.anchor))
            rear = int(np.argmin(self.anchor))
            if self.swing_leg < 0:
                self._start_step(front, self.anchor[rear] - c.step_len,
                                 duration=c.catch_swing_t)
        elif self.state != State.RECOVER:
            # emergency catch step: falling forward onto a yielding ball
            if (self.t > 1.0 and self.swing_leg < 0
                    and pitch_err > c.catch_pitch_err and pitch_vel > 0):
                front = int(np.argmax(self.anchor))
                self._start_step(front, self.anchor[front] + c.catch_step_len,
                                 duration=c.catch_swing_t)
            # pursuit: the stance is too far behind the work point when the
            # arms have straightened; ball-referenced bound on the front anchor
            elbows = data.qpos[self.act_qadr[8:10]]
            front_x = self.anchor.max()
            pursuit = (self.t > 1.0
                       and (self.f_hat > 30.0 or self.state == State.REACH)
                       and ball_x - (front_x + c.step_len) > c.front_to_ball_min
                       and float(np.mean(elbows)) < c.pursuit_elbow)
            self._step_machine(pelvis_x, c.foot_mid0 + c.foot_mid_gain * u_eff,
                               pursuit, ball_x=ball_x)
        else:
            # RECOVER: the feet must follow any recession (escort or braking
            # ride-back). The step machine gets the swing slot first (ball
            # evasion is the critical move); the backward pitch catch only
            # fills a still-free slot.
            self._step_machine(pelvis_x, c.foot_mid0 + c.foot_mid_gain * u_eff,
                               pursuit=False, retreat=True, ball_x=ball_x)
            if (self.t > 1.0 and self.swing_leg < 0
                    and pitch_err < -c.catch_pitch_err and pitch_vel < 0):
                rear = int(np.argmin(self.anchor))
                # pelvis-referenced: the body is being shoved, so a step
                # relative to the stale anchor lands nowhere useful; skip
                # if the rear foot is already at the catch spot
                mid = c.foot_mid0 + c.foot_mid_gain * u_eff
                to = pelvis_x + mid - c.stagger / 2 - c.catch_step_len
                if self.anchor[rear] > to + 0.02:
                    self._start_step(rear, to, duration=c.catch_swing_t)

        # --- legs: world anchors -> pelvis-frame IK ---
        # Stance legs are referenced to where the pelvis SHOULD be, which makes
        # the leg PD a stiff servo on pelvis position (otherwise pelvis x is a
        # free variable and drifts). u presses the desired pelvis toward the ball.
        foot_mid_eff = c.foot_mid0 + c.foot_mid_gain * u_eff
        # continuous pelvis command: anchor updates at step completion would
        # otherwise yank the pelvis out from under the torso
        if self.slip > 0.5:
            # pelvis tracks the down-marching feet (keeps the body vertical
            # over its base while retreating; receding ahead of the feet is
            # what topples it backward). Faster slew so it keeps up with the
            # quick give-way steps.
            target = self.anchor.mean() - foot_mid_eff
            self.pelvis_des += np.clip(target - self.pelvis_des,
                                       -2.0 * c.pelvis_slew * self.dt,
                                       2.0 * c.pelvis_slew * self.dt)
        elif self.state == State.RECOVER:
            # escort the rollback — riding back while braking, never a rigid
            # wall (absorbing the ball's momentum as an impulse topples the
            # strut). Doomed: give way fully, and never slower than a
            # deliberate walk-away (matching a STATIC ball is a lean-on
            # deadlock that pins it mid-slope). Strong: recede a bit slower
            # than the ball so the gap closes gently, the brake bleeds its
            # momentum, and the recession converges to a hold. The clutch
            # cap bounds how far the servo may pull uphill of the actual
            # pelvis; engage it with a slew — snap-releasing the press
            # tension would itself pitch the torso over.
            if doomed:
                self.pelvis_des += min(ball_vx, -0.25) * self.dt
            else:
                self.pelvis_des += 0.6 * min(ball_vx, 0.0) * self.dt
            # cap immediately: holding the press tension while the ball is
            # already returning shoves the torso over during the very window
            # that decides the topple (the joint-level slew smooths the jump).
            # Symmetric: a target running away BELOW the body makes the legs
            # pull the pelvis downhill at the hips — same couple, inverted.
            self.pelvis_des = float(np.clip(self.pelvis_des,
                                            pelvis_x - c.yield_band,
                                            pelvis_x + c.yield_band))
        else:
            target = self.anchor.mean() - foot_mid_eff
            self.pelvis_des += np.clip(target - self.pelvis_des,
                                       -c.pelvis_slew * self.dt,
                                       c.pelvis_slew * self.dt)
        pelvis_x_des = self.pelvis_des
        hip = np.empty(2)
        knee = np.empty(2)
        ankle_extra = np.zeros(2)
        for i in range(2):
            if i == self.swing_leg:
                s = self.swing_s
                fx_w = self.swing_from + (self.swing_to - self.swing_from) * _smooth(s)
                fz_w = c.ankle_sole + c.step_lift * np.sin(np.pi * s)
                fx = fx_w - pelvis_x          # swing foot lands at a world spot
            else:
                fx_w = self.anchor[i]
                fz_w = c.ankle_sole
                fx = fx_w - pelvis_x_des      # stance legs servo the pelvis
            fz = fz_w - pelvis_h
            hip[i], knee[i] = self._leg_ik(fx, fz, pitch)

        # flat soles from MEASURED leg angles (targets may be servo-saturated;
        # commanding the sole for an unrealized pose ratchets the feet downhill)
        hip_q = data.qpos[self.act_qadr[0:2]]
        knee_q = data.qpos[self.act_qadr[2:4]]
        ankle = pitch - hip_q - knee_q
        # stabilization on stance legs only; u biases CoP to the heels so
        # gravity tips the body onto the boulder
        for i in range(2):
            if i != self.swing_leg:
                hip[i] += np.clip(-c.k_pitch_p * pitch_err - c.k_pitch_d * pitch_vel,
                                  -c.pitch_off_clamp, c.pitch_off_clamp)
                ankle[i] += (-c.k_ankle_p * pitch_err - c.k_ankle_d * pitch_vel
                             + c.ankle_cop_gain * u_eff)
        ankle = np.clip(ankle + ankle_extra, -c.ankle_range, c.ankle_range)

        # --- arms ---
        if ski or (self.state == State.RECOVER and doomed and pitch < 0.05):
            # backward lean lost: hands OFF. Pressing the ball while pitched
            # back is a positive-feedback topple — the press reaction is pure
            # backward torque at hand height. The chock stops the boulder.
            sh, el = np.full(2, 0.3), np.full(2, 1.2)
        else:
            sh, el = self._arm_ik(data, ball_x, pitch)

        u_out = np.concatenate([hip, knee, ankle, sh, el])
        u_out = np.clip(u_out, self.ctrlrange[:, 0], self.ctrlrange[:, 1])
        if self.prev_u is None:
            self.prev_u = data.qpos[self.act_qadr].copy()
        du = np.clip(u_out - self.prev_u, -c.slew * self.dt, c.slew * self.dt)
        self.prev_u = self.prev_u + du
        return self.prev_u.copy()

    # ------------------------------------------------------------- internal
    def _measure_force(self, model, data):
        c = self.cfg
        wrench = np.zeros(6)
        self.f_raw = 0.0
        for i in range(data.ncon):
            con = data.contact[i]
            pair = {con.geom1, con.geom2}
            if self.ball_gid in pair and pair & self.biped_gids:
                mujoco.mj_contactForce(model, data, i, wrench)
                self.f_raw += wrench[0]
        self.f_hat += c.ema_alpha * (self.f_raw - self.f_hat)
        self.no_contact_t = 0.0 if self.f_raw > 5.0 else self.no_contact_t + self.dt

    def _doomed(self, ball_x):
        """A stall is unrecoverable when the slick band has the ball (slip
        latched / high on the hill) or the body is too weak to hold it.
        ball_x > 2.0 keeps the rest at the chock out of this rule."""
        c = self.cfg
        return bool(self.slip > 0.5 or ball_x > c.stall_x
                    or (self.stamina < 0.35 and ball_x > 2.0))

    def _fsm(self, d, ball_vx, doomed):
        c = self.cfg
        # glass under the boulder: release and back away, no matter what the
        # ball is doing this instant (it may still be coasting up on the
        # lunge's momentum — pushing more only collapses the stance)
        if self.slip > 0.5:
            if self.state != State.RECOVER:
                self.state = State.RECOVER
                self.calm_time = 0.0
            return
        if self.state == State.PUSH:
            stalled = doomed and ball_vx < 0.05 and self.t > 1.0
            if ball_vx < c.rollback_vel or self.f_hat > c.force_panic or stalled:
                self.state = State.RECOVER
                self.calm_time = 0.0
            elif (d > c.reach_d or self.no_contact_t > c.contact_lost_t) \
                    and not doomed:
                # never pursue a ball the grip cannot hold — chasing uphill
                # into a slipping rollback just re-establishes the lean-on
                self.state = State.REACH
        elif self.state == State.RECOVER:
            if ball_vx >= -0.05:
                self.calm_time += self.dt
                if self.calm_time > c.recover_hold:
                    self.state = State.PUSH
            else:
                self.calm_time = 0.0
        else:  # REACH
            if self.f_hat > 20.0 and d < c.reach_d:
                self.state = State.PUSH

    def _step_machine(self, pelvis_x, foot_mid_eff, pursuit, retreat=False,
                      ball_x=None):
        c = self.cfg
        if self.swing_leg >= 0:
            self.swing_s += self.dt / self.swing_dur
            if self.swing_s >= 1.0:
                self.anchor[self.swing_leg] = self.swing_to
                self.swing_leg = -1
                self.stance_t = 0.0
            return
        self.stance_t += self.dt
        rear = int(np.argmin(self.anchor))
        front = 1 - rear
        ball_surf = (ball_x - c.ball_r) if ball_x is not None else np.inf
        # the ball must never roll onto the front foot: evade. Urgent —
        # bypasses the stance-time gate, applies in both gait modes.
        if self.anchor[front] > ball_surf - 0.15:
            to = max(min(self.anchor[rear] + c.stagger, ball_surf - 0.20),
                     self.anchor[rear] + c.min_spacing)
            if to < self.anchor[front] - 0.01:
                self._start_step(front, to, duration=c.catch_swing_t)
                return
        if retreat:
            # backpedal, mirroring the forward drift triggers: the rear foot
            # steps back when the receding pelvis falls behind its rest gap
            # (with a step of lead); the front foot follows to restore the
            # stagger. Keyed on the COMMANDED pelvis so the feet track the
            # escort, not the lagging body. No stance-time gate.
            pelvis_ref = min(pelvis_x, self.pelvis_des)
            rest_rear = c.stagger / 2 - foot_mid_eff
            if (pelvis_ref - self.anchor[rear]) - rest_rear < -c.step_margin:
                self._start_step(rear, pelvis_ref - rest_rear - c.step_len,
                                 duration=c.catch_swing_t)
            elif self.anchor[front] - self.anchor[rear] > c.stagger + 0.04:
                self._start_step(front,
                                 min(self.anchor[rear] + c.stagger,
                                     ball_surf - 0.20),
                                 duration=c.catch_swing_t)
            return
        if self.stance_t < c.min_stance_t:
            return
        # rest gap = where the anchor would sit relative to the pelvis if no
        # progress had been made; step on drift past it, or in pursuit of the
        # ball pulling ahead (the pelvis is servo-locked to the anchors, so
        # without the pursuit trigger the gait deadlocks)
        rest_rear = c.stagger / 2 - foot_mid_eff
        rest_front = -c.stagger / 2 - foot_mid_eff
        # Step priority:
        # 1. restore the stagger invariant (a wide split is what blocks the
        #    pelvis: the rear leg hits its reach clamp)
        # 2. pursuit extends the FRONT foot (nearly unloaded in the strut;
        #    the rear leg is the loaded driver and must not be lifted first)
        # 3. pelvis-drift safety triggers
        split = self.anchor[front] - self.anchor[rear]
        if split > c.stagger + 0.04:
            self._start_step(rear, self.anchor[front] - c.stagger)
        elif pursuit and split < c.stagger + c.step_len / 2:
            self._start_step(front, self.anchor[front] + c.step_len)
        elif (pelvis_x - self.anchor[rear]) - rest_rear > c.step_margin:
            to = min(self.anchor[rear] + c.step_len, self.anchor[front] - c.min_spacing)
            if to > self.anchor[rear] + 0.02:
                self._start_step(rear, to)
        elif (pelvis_x - self.anchor[front]) - rest_front > c.step_margin:
            self._start_step(front, self.anchor[front] + c.step_len)

    def _start_step(self, leg, to_x, duration=None):
        self.swing_leg = leg
        self.swing_s = 0.0
        self.swing_dur = duration or self.cfg.swing_t
        self.swing_from = self.anchor[leg]
        self.swing_to = to_x
        self.phase += np.pi  # cosmetic gait phase for the observation

    def _leg_ik(self, foot_x, foot_z, pitch):
        """Hip/knee targets putting the ankle at (foot_x, foot_z) rel pelvis, world axes."""
        c = self.cfg
        r = np.hypot(foot_x, foot_z)
        r = np.clip(r, 0.30, c.leg_l1 + c.leg_l2 - 0.005)
        cos_b = np.clip((r**2 - c.leg_l1**2 - c.leg_l2**2) / (2 * c.leg_l1 * c.leg_l2), -1.0, 1.0)
        beta = np.arccos(cos_b)  # knee bend, 0 = straight
        leg_angle = np.arctan2(foot_x, -foot_z)
        thigh_world = leg_angle + np.arctan2(c.leg_l2 * np.sin(beta),
                                             c.leg_l1 + c.leg_l2 * np.cos(beta))
        return thigh_world + pitch, -beta

    def _arm_ik(self, data, ball_x, pitch):
        """Paddle centers to (ball surface + penetration, hand_z); when out of
        reach, the straight arm points at the target so the compression load
        path stays aligned."""
        c = self.cfg
        zt = c.hand_z
        dz_ball = zt - c.ball_center_z
        x_surf = ball_x - np.sqrt(max(c.ball_r**2 - dz_ball**2, 1e-6))
        # weak hands hover at/off the surface instead of pressing in — the
        # arm servos are stiff enough to hold the ball by themselves, so both
        # slip and fatigue must gate the grip, not just the body geometry
        grip = ((1.0 - self.slip)
                * (c.stamina_floor + (1.0 - c.stamina_floor) * self.stamina))
        xt = x_surf + c.penetration * grip - 0.01 * (1.0 - grip)

        sh = np.empty(2)
        el = np.empty(2)
        for i, bid in enumerate([self.sh_l, self.sh_r]):
            sx, sz = data.xpos[bid][0], data.xpos[bid][2]
            dx, dz = xt - sx, zt - sz
            r = np.hypot(dx, dz)
            alpha = np.arctan2(dx, -dz)
            rmax = c.l1 + c.l2 - 0.005
            if r >= rmax:
                sh[i], el[i] = alpha + pitch + 0.05, 0.1
                continue
            r = max(r, 0.15)
            cos_e = np.clip((r**2 - c.l1**2 - c.l2**2) / (2 * c.l1 * c.l2), -1.0, 1.0)
            e = np.arccos(cos_e)
            theta1 = alpha - np.arctan2(c.l2 * np.sin(e), c.l1 + c.l2 * np.cos(e))
            sh[i] = theta1 + pitch
            el[i] = e
        return sh, el


def _smooth(s: float) -> float:
    """Smoothstep: zero velocity at both ends of the swing."""
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)
