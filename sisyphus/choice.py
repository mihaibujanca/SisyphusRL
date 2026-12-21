"""Choose between already verified rises, without changing their motor targets."""

from dataclasses import dataclass

import mujoco
import numpy as np

from .motor_search import pitch_origin

STYLES = ("direct", "roll", "quick", "compact")


@dataclass(frozen=True)
class Motion:
    """Measurements from a private replay up to the handoff to Classic."""

    kind: str
    seconds: float
    retreat_m: float

    @classmethod
    def measure(cls, search, plan):
        b = search.preview
        mujoco.mj_copyData(b.data, b.model, search.body.data)
        q = b.data.qpos
        start, origin = q[0], pitch_origin(q[2])
        lowest = start
        rolled = False
        for action in plan:
            b.advance(action)
            lowest = min(lowest, q[0])
            rolled |= abs(q[2] - origin) >= np.pi
        return cls("roll" if rolled else "direct", len(plan) * b.dt, float(start - lowest))

    def rank(self, style):
        if style == "quick":
            return self.seconds, self.retreat_m
        if style == "compact":
            return self.retreat_m, self.seconds
        return self.kind != style, self.retreat_m, self.seconds


@dataclass(frozen=True)
class Preference:
    """A soft style preference with epsilon-greedy selection among verified plans."""

    style: str
    explore: float = 0.0
    attempts: int = 3
    seed: int = 0

    def __post_init__(self):
        if self.style not in STYLES:
            raise ValueError(f"Unknown recovery style {self.style}")
        if not 0 <= self.explore <= 1:
            raise ValueError("Exploration must be between 0 and 1")
        if self.attempts < 1 or self.seed < 0:
            raise ValueError("Choose positive extra attempts and a non-negative choice seed")

    def choose(self, motions, rng):
        """Return the preferred and executed indices. Exploration picks a different plan."""
        best = min(range(len(motions)), key=lambda i: motions[i].rank(self.style))
        if len(motions) > 1 and rng.random() < self.explore:
            other = int(rng.integers(len(motions) - 1))
            return best, other + int(other >= best)
        return best, best
