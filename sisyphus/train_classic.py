"""Learn a two-palm push using the old climber's staggered stride as a reference."""

import argparse
from pathlib import Path

import mujoco
from mujoco.rollout import Rollout
import numpy as np

from .evaluate_push import sole_clearance
from .push import ContactAudit, PushPolicy, observation, push_body, rollout
from .train_push import train


REFERENCE = Path(__file__).resolve().parents[1] / "references" / "climb_stride.npy"
# Separate legs, shared shoulders and elbows. Explore smaller changes in the arms.
SCALE = np.array([.48, .48, .48, .48, .6, .6, .12, .10])
# Feature rows with a bias at index zero. Root height, tilt, forward and pitch
# velocities, relative distance and speed of the boulder, and its spin.
FEEDBACK = [1, 2, 14, 16, 27, 29, 31]


def reference():
    """Each sample contains 16 positions, 16 velocities and 10 actuator targets."""
    stride = np.load(REFERENCE)
    # Use the arm that pushed in the demonstration as the example for both arms.
    stride[:, 9:11] = stride[:, 11:13]
    stride[:, 25:27] = stride[:, 27:29]
    return stride


def expand(weights):
    """Send equal arm commands. Actual forces are determined by physics."""
    return weights[..., [0, 1, 2, 3, 4, 5, 6, 6, 7, 7]]


def features(policy, stride, load):
    time = np.arange(len(stride)) * 2 * np.pi / len(stride)
    forces = np.tile([load, 0, 0, load, 0, 0], (len(stride), 1))
    obs = observation(np.c_[time, stride[:, :32]], forces)
    return np.tanh((obs - policy.center) * policy.scale)


def initialize(body, policy, stride):
    """Fit the old servo targets by ridge regression with a posture feedback prior."""
    phase = np.arange(len(stride)) * 2 * np.pi / len(stride)
    x = np.c_[np.ones(len(stride)), features(policy, stride, 0), np.sin(phase), np.cos(phase)]
    y = 2 * (stride[:, 32:42] - body.low) / (body.high - body.low) - 1 - policy.rest
    y = y[:, [0, 1, 2, 3, 4, 5, 7, 9]]
    prior = np.zeros((policy.shape[0], 8))
    prior[2, 6], prior[1, 6] = .9, -1.3
    prior[[2, 16], :2] = -1.1
    prior[[2, 16], 4:6] = -1.
    reg = np.array([.0001] + [2] * len(policy.center) + [.05, .05])
    return prior + np.linalg.solve(x.T @ x + np.diag(reg), x.T @ (y - x @ prior))


def similarity(q, vx, target, tolerance):
    # Exclude absolute position so the stride can repeat anywhere on the hill.
    err = ((q[..., 1:9] - target[..., 1:9]) / [.065, .105, .23, .26, .23, .23, .26, .23])**2
    pose = np.exp(-.5 * err.mean(axis=-1))
    pace = np.exp(-.5 * ((vx - target[..., 29]) / tolerance)**2)
    arms = np.exp(-.5 * ((q[..., 11] - target[..., 11]) / .22)**2
                  - .5 * ((q[..., 12] - target[..., 12]) / .32)**2)
    return pose, pace, arms


def imitate(stride, trajectory):
    total = 0.
    for t, (state, forces) in enumerate(trajectory, 1):
        a = stride[(t - 1) % len(stride)]
        pose, pace, arms = similarity(state[:, 1:17], state[:, 30], a, .32)
        load = np.clip(forces[:, ::3].min(axis=1) / 22, 0, 1)
        total += pose * (1.6 + .5 * pace + .35 * arms) + .55 * load * arms + .2 * pace
    return total / t


def refine(stride, trajectory, audit):
    """After entry match the foot clearance and pace. Count loaded palms at 500 Hz."""
    s = np.stack([state for state, _ in trajectory])[30:]
    a = stride[np.arange(30, 30 + len(s)) % len(stride)]
    pose, pace, _ = similarity(s[..., 1:17], s[..., 30], a[:, None], .18)
    arms = np.exp(-.5 * ((s[..., 12] - a[:, None, 11]) / .2)**2
                  - .5 * ((s[..., 13] - a[:, None, 12]) / .25)**2)
    target = sole_clearance(np.c_[np.zeros(len(a)), a])
    foot_err = (sole_clearance(s) - target[:, None]) / .055
    feet = np.exp(-.5 * np.mean(foot_err**2, axis=-1))
    quality = pose * (1.6 + .7 * pace + .35 * arms + .4 * feet) + .2 * pace
    return quality.mean(axis=0) + 1.4 * audit.both / audit.samples


def centered_update(delta, mean):
    """Keep the average command near its fitted value while changing feedback."""
    scaled = delta * SCALE
    scaled[..., 0, :] *= .1
    scaled[..., 0, :] -= np.einsum("i,...ij->...j", mean, scaled)
    return scaled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Use a positive thread count")
    args.run.mkdir(parents=True, exist_ok=False)
    stride = reference()
    body = push_body()
    policy = PushPolicy(body, 1 / (body.dt * len(stride)))
    base = initialize(body, policy, stride)
    mean = np.r_[0, features(policy, stride, 30).mean(axis=0), 0, 0]

    def stage(name, seed, stages, initial, transform, *, audit=False):
        folder = args.run / name
        folder.mkdir()
        scene = push_body(audit=audit)
        workers = [mujoco.MjData(scene.model) for _ in range(args.threads)]
        with Rollout(nthread=args.threads) as pool:
            def simulate(batch, start, steps):
                meter = ContactAudit(scene.model, len(batch)) if audit else None
                trajectory = rollout(scene, pool, workers, policy, transform(batch),
                                     start, steps, measure=meter)
                return refine(stride, trajectory, meter) if audit else imitate(stride, trajectory)

            return train(folder, simulate, np.random.default_rng(seed), scene, initial, stages)

    fit = stage("imitate", 42, [(85, .08, 110, .085), (150, .28, 110, .055),
                                (210, .6, 75, .035), (285, 1., 5, .022)],
                np.zeros_like(base), lambda w: expand(base + SCALE * w))

    def adjust(delta):
        return expand(base + fit * SCALE + centered_update(delta, mean))

    delta = stage("contact", 16, [(430, 1., 55, .068)], np.zeros_like(base), adjust, audit=True)

    def stabilize(correction):
        change = np.zeros((*correction.shape[:-2], *base.shape))
        change[..., FEEDBACK, :] = correction
        return adjust(delta + change)

    correction = stage("steady", 77, [(290, 1.3, 60, .21)],
                       np.zeros((len(FEEDBACK), 8)), stabilize, audit=True)
    np.savez(args.run / "policy.npz", weights=stabilize(correction), frequency=policy.frequency)


if __name__ == "__main__":
    main()
