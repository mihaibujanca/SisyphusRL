"""Random, finite-duration pushes and feedback policies for the same motor interface."""

import numpy as np


def push_schedule(body, rng, limit, steps, count=2):
    """Forces on body centers in the slope frame, in N. Limit is in N s.

    Jitter one push per time window. Leave at least 1.5 s after the last
    push to measure recovery. The policy never receives this schedule.
    """
    duration = round(0.10 / body.dt)
    first = round(0.3 / body.dt)
    end = steps - round(1.5 / body.dt)
    edges = np.linspace(first, end, count + 1, dtype=int)
    forces = np.zeros((steps, body.model.nbody, 6))
    for lo, hi in zip(edges, edges[1:]):
        start = rng.integers(lo, hi - duration + 1)
        part = rng.integers(1, body.model.nbody)
        angle = rng.uniform(-np.pi, np.pi)
        impulse = rng.uniform(0.5, 1.0) * limit
        force = impulse / (duration * body.dt)
        forces[start:start + duration, part, :3] = force * np.array(
            [np.cos(angle), 0, np.sin(angle)]
        )
    return forces


def stable(height, vx, vz, omega):
    """Match the original standing benchmark for scalar or batched states."""
    return (height >= 0.95) & (np.hypot(vx, vz) < 0.25) & (np.abs(omega) < 0.5)


class _Feedback:
    def __init__(self, body):
        self.reference = body.standing_obs.astype(float)
        self.neutral = body.standing_action

    def reset(self):
        """Stateless policies have no episode history."""

    def features(self, obs):
        error = obs - self.reference
        # Scale joint angles, root velocities and joint velocities for search.
        error[..., 3:13] *= 0.25
        error[..., 13:16] *= 0.2
        error[..., 16:] *= 0.025
        return error


class BalancePolicy(_Feedback):
    """Linear feedback around the standing reset. Each joint acts independently."""

    def __init__(self, body, weights):
        super().__init__(body)
        if weights.shape[-2:] != (self.reference.size, self.neutral.size):
            raise ValueError("Expected one weight per observation and motor pair")
        self.weights = weights

    def action(self, obs):
        offsets = np.einsum("...i,...ij->...j", self.features(obs), self.weights)
        return np.clip(self.neutral + offsets, -1, 1)


class NeuralBalancePolicy(_Feedback):
    """One tanh layer, with optional recurrent connections. One state per trial."""

    width = 16

    @classmethod
    def shape(cls, body, recurrent=False):
        rows = body.standing_obs.size + 1 + body.model.nu
        return (rows + cls.width * int(recurrent), cls.width)

    def __init__(self, body, weights):
        super().__init__(body)
        dims = weights.shape[-2:]
        if dims not in (self.shape(body), self.shape(body, True)):
            raise ValueError(f"Invalid network shape {dims}")
        n = self.reference.size
        self.inputs = weights[..., :n, :]
        self.bias = weights[..., n, :]
        end = n + 1 + body.model.nu
        self.outputs = weights[..., n + 1:end, :]
        self.recurrent = weights[..., end:, :]
        self.reset()

    def reset(self):
        self.hidden = np.zeros_like(self.bias)

    def action(self, obs):
        z = np.einsum("...i,...ij->...j", self.features(obs), self.inputs)
        if self.recurrent.size:
            z += np.einsum("...i,...ij->...j", self.hidden, self.recurrent)
        # Keep the same equilibrium as the linear policy at zero error.
        hidden = np.tanh(z + self.bias) - np.tanh(self.bias)
        if self.recurrent.size:
            self.hidden = hidden
        offsets = np.einsum("...i,...ji->...j", hidden, self.outputs)
        return np.clip(self.neutral + offsets, -1, 1)


def make_policy(body, weights):
    if weights.shape[-2:] == (body.standing_obs.size, body.model.nu):
        return BalancePolicy(body, weights)
    return NeuralBalancePolicy(body, weights)
