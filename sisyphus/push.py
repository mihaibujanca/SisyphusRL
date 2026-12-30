"""Start in contact and observe the free boulder in the slope frame."""

from pathlib import Path

import mujoco
import numpy as np

from .humanoid import Humanoid
from .transfer import transfer_body


POLICIES = Path(__file__).resolve().parents[1] / "policies"
STYLES = {"classic": POLICIES / "push_classic.npz",
          "braced": POLICIES / "push_braced.npz",
          "stoic": POLICIES / "push_stoic.npz",
          "low": POLICIES / "push_hands.npz",
          "thigh": POLICIES / "push_thigh.npz"}


def push_body(*, audit=False, mass=38.):
    body = transfer_body(hand_sensors=True, audit=audit, mass=mass)
    return prepare_push(body)


def prepare_push(body):
    """Initialize the policy reference pose on a compiled boulder scene."""
    state = reset_contact(body)
    body.contact_obs = observation(state, body.data.sensordata)
    body.contact_action = 2 * (body.data.ctrl - body.low) / (body.high - body.low) - 1
    return body


def reset_contact(body, shoulder=.72, elbow=.95):
    """Place a resting sphere tangent to both hands, without pinning anything."""
    body.reset()
    m, d = body.model, body.data
    for side in ("l", "r"):
        d.joint(f"shoulder_{side}").qpos[0] = shoulder
        d.joint(f"elbow_{side}").qpos[0] = elbow
    d.ctrl[:] = d.qpos[m.jnt_qposadr[m.actuator_trnid[:, 0]]]
    ball = m.geom("ball").id
    hand = m.geom("paddle_l").id
    d.qpos[-2] = m.geom_size[ball, 0]
    lo, hi = .8, 1.8
    for _ in range(28):
        d.qpos[-3] = (lo + hi) / 2
        mujoco.mj_fwdPosition(m, d)
        if mujoco.mj_geomDistance(m, d, hand, ball, 2, None) < -1e-6:
            lo = d.qpos[-3]
        else:
            hi = d.qpos[-3]
    mujoco.mj_forward(m, d)
    return np.r_[d.time, d.qpos, d.qvel]


def observation(state, forces):
    """Body, relative position and velocity, spin rate, then each hand's x/z load."""
    # mjSTATE_FULLPHYSICS packs time, 16 positions and 16 velocities.
    q, v = state[..., 1:17], state[..., 17:]
    return np.concatenate((
        Humanoid.observation(q[..., :13], v[..., :13]),
        q[..., 13:15] - q[..., :2], v[..., 13:15] - v[..., :2],
        v[..., 15:], forces[..., [0, 2, 3, 5]],
    ), axis=-1)


class PushPolicy:
    """Linear readout of scaled state, optionally augmented by a phase pair."""

    def __init__(self, body, frequency=0.):
        self.frequency = frequency
        self.center = body.contact_obs
        self.scale = np.array([1, 1, 1] + [.6] * 10 + [.4, .4, .18] + [.05] * 10
                              + [1, 1, .4, .4, .25] + [.005] * 4)
        self.rest = body.contact_action
        self.shape = (len(self.center) + (3 if frequency else 1), len(self.rest))

    def action(self, weights, obs, time=0.):
        features = np.tanh((obs - self.center) * self.scale)
        if self.frequency:
            phase = 2 * np.pi * time * self.frequency
            clock = np.stack((np.sin(phase), np.cos(phase)), axis=-1)
            clock = np.broadcast_to(clock, (*features.shape[:-1], 2))
            features = np.concatenate((features, clock), axis=-1)
        delta = np.einsum("...i,...ij->...j", features, weights[..., 1:, :])
        return np.clip(self.rest + weights[..., 0, :] + delta, -1, 1)


class PushController:
    """Execute a saved pushing policy on the current scene without resetting it."""

    def __init__(self, body, checkpoint):
        self.body = body
        self.residual = None
        self.select(checkpoint)
        self.enter()

    def select(self, checkpoint):
        """Route actions by style or file. Keep phase, contacts and live physics intact."""
        with np.load(STYLES.get(checkpoint, checkpoint)) as saved:
            policy = PushPolicy(self.body, float(saved["frequency"]))
            weights = saved["weights"]
        if weights.shape != policy.shape:
            raise ValueError("Invalid pushing policy shape")
        self.policy, self.weights = policy, weights

    def enter(self):
        """Restart the policy clock and read the current contact forces."""
        self.steps = 0
        self.forces = self.body.data.sensordata[:6].copy()

    def step(self):
        """Advance the live scene one control interval, retaining solver state."""
        b = self.body
        d = b.data
        obs = observation(np.r_[d.time, d.qpos, d.qvel], self.forces)
        action = self.policy.action(self.weights, obs, self.steps * b.dt)
        if self.residual is not None:
            action = np.clip(action + self.residual, -1, 1)
        d.ctrl[:] = b.low + (action + 1) * .5 * (b.high - b.low)
        self.forces.fill(0.)
        for _ in range(b.substeps):
            mujoco.mj_step(b.model, d)
            self.forces += d.sensordata[:6]
        self.forces /= b.substeps
        self.steps += 1
        mujoco.mj_forward(b.model, d)


def trial(body, rng, level, steps):
    """Same pose for both arms. Disturbances change planar root velocities."""
    offsets = level * rng.uniform(-1, 1, 2)
    start = reset_contact(body, .72 + .12 * offsets[0], .95 + .1 * offsets[1])
    kicks = {}
    if level:
        for t in range(25, steps - 10, 65):
            kicks[t + rng.integers(-10, 10)] = level * rng.uniform(-1, 1, 3) * [.4, .15, .55]
    return start, body.data.sensordata[:6].copy(), kicks


def trials(body, seeds, level, steps):
    starts, forces, kicks = [], [], {}
    for i, seed in enumerate(seeds):
        start, force, events = trial(body, np.random.default_rng(seed), level, steps)
        starts.append(start)
        forces.append(force)
        for t, velocity in events.items():
            if t not in kicks:
                kicks[t] = np.zeros((len(seeds), 3))
            kicks[t][i] = velocity
    return np.stack(starts), np.stack(forces), kicks


class ContactAudit:
    """Integrate each body's positive uphill force on the sphere at physics rate."""

    def __init__(self, model, batch):
        self.dt = model.opt.timestep
        self.parts = [model.geom(model.sensor_objid[i]).name for i in range(model.nsensor)]
        self.impulses = np.zeros((batch, len(self.parts)))
        self.both = np.zeros(batch)
        self.samples = 0

    def __call__(self, sensors):
        # Each netforce sensor returns x,y,z in the slope frame, palms first.
        uphill = sensors[:, :, ::3]
        self.impulses += self.dt * np.maximum(uphill, 0).sum(axis=1)
        self.both += (uphill[:, :, :2] > 1.).all(axis=2).sum(axis=1)
        self.samples += uphill.shape[1]

    def palm_share(self):
        total = self.impulses.sum(axis=1)
        palms = self.impulses[:, :2].sum(axis=1)
        return np.divide(palms, total, out=np.zeros_like(total), where=total > 0)

    def metrics(self):
        return dict(both_fraction=self.both / self.samples, palm_share=self.palm_share(),
                    **{f"{part}_ns": impulse for part, impulse in zip(self.parts, self.impulses.T)})


def rollout(body, pool, workers, policy, weights, initial, steps, *, blind=False, measure=None):
    """Batch policies on a shared trial, or a single policy on a batch of trials."""
    start, forces, kicks = initial
    batch = np.broadcast_shapes((1,), start.shape[:-1], weights.shape[:-2])
    state = np.broadcast_to(start, (*batch, start.shape[-1])).copy()
    forces = np.broadcast_to(forces, (*batch, 6))
    controls = np.empty((*batch, body.substeps, body.model.nu))
    for t in range(steps):
        if t in kicks:
            state = state.copy()
            state[:, 17:20] += kicks[t]
        obs = observation(state, forces)
        if blind:
            obs[:, 26:] = policy.center[26:]
        action = policy.action(weights, obs, t * body.dt)
        controls[:] = (body.low + (action + 1) * .5 * (body.high - body.low))[:, None, :]
        trajectory, sensors = pool.rollout(body.model, workers, state, controls)
        state = trajectory[:, -1]
        if measure is not None:
            measure(sensors)
        forces = sensors[:, :, :6].mean(axis=1)
        yield state, forces

def palm_position(state):
    """Palm heights relative to ball centre and uphill reach from the shoulders."""
    pitch = state[..., 3:4]
    arm = state[..., 10:14:2] - pitch
    forearm = arm + state[..., 11:14:2]
    shoulder = state[..., 2:3] + .44 * np.cos(pitch)
    z = shoulder - .28 * np.cos(arm) - .27 * np.cos(forearm)
    return z - state[..., 15:16], .28 * np.sin(arm) + .27 * np.sin(forearm)
