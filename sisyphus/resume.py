"""Choose a short transition from a paused body into the original Classic gait."""

from copy import copy

import mujoco
import numpy as np

from .humanoid import low
from .push import POLICIES
from .reversals import STEEP_START

WEIGHTS = POLICIES / "resume_classic.npz"


def targets(start, knots, tick, steps):
    """Interpolate normalized servo targets from the live command at release."""
    phase = (tick + 1) / steps * knots.shape[-2]
    segment = int(phase)
    if segment == knots.shape[-2]:
        return knots[..., -1, :]
    previous = start if segment == 0 else knots[..., segment - 1, :]
    fraction = phase - segment
    return (1 - fraction) * previous + fraction * knots[..., segment, :]


class Transition:
    def __init__(self, body, knots, steps):
        self.body, self.knots, self.steps = body, knots, steps
        self.start = (body.data.ctrl - body.low) * 2 / (body.high - body.low) - 1
        self.tick = 0

    def step(self):
        self.body.advance(targets(self.start, self.knots, self.tick, self.steps))
        self.tick += 1


def preview(attempt):
    """Isolate solver state, grip and controller clock. Keep the live hill's peak."""
    trial = copy(attempt)
    trial.body = b = copy(attempt.body)
    b.model = copy(attempt.body.model)
    b.data = mujoco.MjData(b.model)
    mujoco.mj_copyData(b.data, b.model, attempt.body.data)
    trial.actor = copy(attempt.actor)
    trial.actor.body = b
    return trial


def transfer(a, knots, steps, advance):
    """Run only the transfer. Preserve the low-head streak for the next controller."""
    b = a.body
    classic = a.actor
    a.actor = Transition(b, knots, steps)
    down = 0
    try:
        for _ in range(steps):
            advance("transition")
            down = down + 1 if low(b) else 0
            if down >= round(0.10 / b.dt) or a.rolled_back or b.data.qpos[13] >= STEEP_START:
                return None
    finally:
        a.actor = classic
    return down


def execute(a, knots, steps, advance):
    down = transfer(a, knots, steps, advance)
    if down is None:
        return dict(outcome="failed_transition")
    return climb(a, advance, down)


def climb(a, advance, down=0):
    """Measure only the climb under Classic, excluding any transition."""
    b, classic = a.body, a.actor
    d = b.data
    classic.enter()
    start = d.qpos[13]
    contact = []
    outcome = "timeout"
    for _ in range(round(20 / b.dt)):
        advance("classic")
        contact.append(bool((classic.forces[[0, 3]] > 1).all()))
        down = down + 1 if low(b) else 0
        if down >= round(0.10 / b.dt):
            outcome = "fall"
            break
        if a.rolled_back:
            outcome = "rollback"
            break
        if d.qpos[13] >= STEEP_START:
            outcome = "steep"
            break
    return dict(
        outcome=outcome,
        classic_s=len(contact) * b.dt,
        progress_m=float(d.qpos[13] - start),
        both=float(np.mean(contact[-round(1 / b.dt) :])),
    )


def choose(a):
    """Take the first timing that predicts uphill progress with both palms loaded."""
    with np.load(WEIGHTS) as weights:
        for name, steps in [
            ("long", 50),
            ("short", 20),
            ("long", 68),
            ("short", 21),
            ("long", 55),
            ("short", 18),
            ("long", 45),
            ("short", 23),
        ]:
            knots = weights[name]
            trial = preview(a)
            row = execute(trial, knots, steps, lambda _: trial.climb_step())
            if (
                row["outcome"] == "steep"
                and row["classic_s"] >= 0.2
                and row["progress_m"] > 0
                and row["both"] > 0.5
            ):
                return name, knots, steps
    return None


def resume(a, advance):
    # Matched abrupt restart for measurement only. It never steers the selection.
    baseline = preview(a)
    direct = climb(baseline, lambda _: baseline.climb_step())
    choice = choose(a)
    if choice is None:
        return dict(outcome="no_plan", direct_outcome=direct["outcome"])
    name, knots, steps = choice
    result = execute(a, knots, steps, advance)
    return dict(
        direct_outcome=direct["outcome"], transition=name, transition_s=steps * a.body.dt, **result
    )
