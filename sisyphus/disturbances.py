"""Reproducible physical disturbances. The actor never sees the schedule."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Schedule:
    kind: str
    forces: np.ndarray
    hold: np.ndarray


def sample(body, rng, steps, kind=None, start=None):
    """Mix short impacts, longer loads, repeated hits, and missed commands."""
    if kind is None:
        kind = rng.choice(["clean", "impact", "impact", "load", "double", "hold"])
    forces = np.zeros((steps, body.model.nbody, 6))
    hold = np.zeros(steps, dtype=bool)
    if kind == "clean":
        return Schedule(kind, forces, hold)
    if start is None:
        start = int(rng.integers(1, max(2, steps - 22)))
    if kind == "hold":
        hold[start:start+rng.integers(2, 8)] = True
    else:
        for i in range(2 if kind == "double" else 1):
            t = start if not i else start + rng.integers(6, 16)
            duration = rng.integers(10, 21) if kind == "load" else rng.integers(2, 8)
            part = rng.integers(1, body.model.nbody)
            angle = rng.uniform(-np.pi, np.pi)
            impulse = rng.uniform(2, 11) if kind != "load" else rng.uniform(5, 20)
            f = impulse / (duration * body.dt)
            forces[t:t+duration, part, :3] += f * np.array([np.cos(angle), 0, np.sin(angle)])
    return Schedule(kind, forces, hold)
