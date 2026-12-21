"""Private previews shared by the live cycle and recovery experiments."""

from copy import copy

import mujoco
import numpy as np

from .humanoid import grounded
from .motor_search import MotorSearch
from .push import PushController, rollout

PREVIEW_SECONDS = {"original": 3.5, "stand": 1.0, "contact": 3.5, "uphill": 3.5, "hold": 8.0}
SUPPORT_SECONDS = 1.0
LOAD_SECONDS = 0.6
MIN_PALM_LOAD = 20.0


class Support:
    """Allow a lean into the stone while requiring a sustained foothold."""

    def __init__(self, dt):
        self.required = round(0.30 / dt)
        self.high = True
        self.ticks = 0
        self.up = False

    def update(self, body):
        self.high &= body.head_height >= 1.0
        supported = body.head_height >= 1.28 and grounded(body)
        self.ticks = self.ticks + 1 if supported else 0
        self.up = self.high and (self.up or self.ticks >= self.required)


class HandoffSearch(MotorSearch):
    """Shared end-of-rise checks for both free and guided motor searches.

    Use a parallel approximation to shortlist poses. Check each shortlisted
    plan again from the exact landing, including live solver and contact state.
    Only the original check ranks candidates by speed.
    """

    def __init__(self, body, pool, threads, *, handoff="original"):
        super().__init__(body, pool, threads)
        if handoff not in PREVIEW_SECONDS:
            raise ValueError(f"Unknown handoff test {handoff}")
        self.handoff = handoff
        self.load_steps = round(LOAD_SECONDS / body.dt)
        self.preview = copy(body)
        self.preview.data = mujoco.MjData(body.model)
        self.push = PushController(self.preview, "classic")

    def candidates(self, states):
        initial = states, np.zeros((len(states), 6)), {}
        seconds = SUPPORT_SECONDS if self.handoff == "stand" else 2.7
        trials = rollout(
            self.body,
            self.pool,
            self.workers,
            self.push.policy,
            self.push.weights,
            initial,
            round(seconds / self.body.dt),
        )
        history = np.stack(
            [np.c_[self.height(s), s[:, 1], s[:, 14], f[:, 0] + f[:, 3]] for s, f in trials]
        )
        head, pelvis, stone, load = history.transpose(2, 0, 1)
        high = head.min(axis=0)
        if self.handoff == "stand":
            return np.flatnonzero(high >= 1.0)

        loaded = load[-self.load_steps :].mean(axis=0) > MIN_PALM_LOAD
        progress = np.minimum(stone[-1] - states[:, 14], pelvis[-1] - states[:, 1])
        if self.handoff == "original":
            good = (high > 1.0) & loaded & (progress > 0.55) & (stone[-1] > stone[-40] + 0.16)
            return np.flatnonzero(good)[np.argsort(-progress[good])]
        good = (high >= 1.0) & loaded
        if self.handoff == "uphill":
            good &= progress > 0
        return np.flatnonzero(good)

    def verify(self, plan):
        b = self.preview
        mujoco.mj_copyData(b.data, b.model, self.body.data)
        for action in plan:
            b.advance(action)
        x, stone = b.data.qpos[[0, 13]]
        self.push.enter()
        support = Support(b.dt)
        seconds = PREVIEW_SECONDS[self.handoff]
        loads = []
        for step in range(round(seconds / b.dt)):
            self.push.step()
            if b.head_height < 1.0:
                return False
            if self.handoff != "original" and step < round(SUPPORT_SECONDS / b.dt):
                support.update(b)
            loads.append(self.push.forces[0] + self.push.forces[3])

        if self.handoff == "original":
            return b.data.qpos[13] > stone + 1.0 and b.data.qpos[0] > stone - 0.4
        if self.handoff == "uphill" and (b.data.qpos[13] <= stone or b.data.qpos[0] <= x):
            return False
        return support.up and (
            self.handoff == "stand" or np.mean(loads[-self.load_steps :]) > MIN_PALM_LOAD
        )
