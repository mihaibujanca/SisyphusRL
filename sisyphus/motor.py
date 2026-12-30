"""Explicit motor skills for one continuous Combined scene, with no reward or scheduler."""

from dataclasses import dataclass
from math import isclose, isfinite
from time import perf_counter

import numpy as np

from . import resume
from .cycle import Cycle
from .humanoid import low
from .pause import SECONDS, Pause
from .push import STYLES
from .reversals import STEEP_START

GAITS = tuple(STYLES)


@dataclass(frozen=True)
class State:
    """Live observations only. Distances and velocities use the slope frame."""

    time_s: float
    phase: str
    available: tuple[str, ...]
    gait: str
    gait_s: float
    trigger: str | None
    head_m: float
    pitch_rad: float
    body_x: float
    body_vx: float
    stone_x: float
    stone_vx: float
    palm_n: tuple[float, float]


@dataclass(frozen=True)
class Result:
    action: str
    outcome: str
    before: State
    after: State
    planning_s: float = 0.0
    requested_gait: str | None = None
    transition: str | None = None
    motion: str | None = None
    peak_x: float | None = None
    steep_s: float | None = None

    @property
    def seconds(self):
        return round(self.after.time_s - self.before.time_s, 8)

    @property
    def progress_m(self):
        return self.after.stone_x - self.before.stone_x


class Motor:
    """The caller owns the rollout pool and chooses every action, including retries."""

    def __init__(
        self,
        pool,
        threads,
        *,
        seed,
        mass=50,
        slope=9,
        gait="classic",
        search_seed=0,
        preference=None,
        record=False,
    ):
        if gait not in GAITS:
            raise ValueError(f"Unknown gait {gait}")
        self._cycle = Cycle(
            pool,
            threads,
            seed=seed,
            mass=mass,
            slope=slope,
            search_seed=search_seed,
            handoff="hold",
            preference=preference,
        )
        if gait != "classic":
            self._cycle.attempt.actor.select(gait)
        self._gait = gait
        self._can_pause = mass == 50 and slope == 9
        self._paused = False
        self._terminal = None
        self._frames = [] if record else None
        self._phases = []
        self._seed = seed

    def _record(self, phase):
        if self._frames is not None:
            d = self._cycle.body.data
            self._frames.append(np.r_[d.time, d.qpos, d.qvel])
            self._phases.append(phase)

    def trace(self):
        """Return a replay.py trace of live ticks only. Recording is opt-in."""
        if not self._frames:
            raise ValueError("Run at least one tick with record=True")
        a = self._cycle.attempt
        return dict(
            frames=np.stack(self._frames),
            phase=np.array(self._phases),
            start=a.start,
            mass=float(a.body.model.body("ball").mass[0]),
            slope=a.slope,
            seed=self._seed,
        )

    def observe(self):
        c = self._cycle
        a, b = c.attempt, c.body
        d = b.data
        phase = c.phase
        if self._terminal:
            phase, available = self._terminal, ()
        elif self._paused:
            phase, available = "paused", ("resume",)
        elif phase == "rise":
            available = ("tick",)
        elif phase == "landed":
            available = ("recover",)
        else:
            available = ("push",)
            if (
                self._can_pause
                and self._gait == "classic"
                and phase == "push"
                and d.qpos[13] < STEEP_START
                and not a.rolled_back
                and not low(b)
            ):
                available += ("pause",)
        return State(
            time_s=round(d.time, 8),
            phase=phase,
            available=available,
            gait=self._gait,
            gait_s=a.actor.steps * b.dt,
            trigger=c.trigger,
            head_m=b.head_height,
            pitch_rad=float(d.qpos[2]),
            body_x=float(d.qpos[0]),
            body_vx=float(d.qvel[0]),
            stone_x=float(d.qpos[13]),
            stone_vx=float(d.qvel[13]),
            palm_n=tuple(map(float, d.sensordata[[0, 3]])),
        )

    def _require(self, action):
        state = self.observe()
        if action not in state.available:
            raise ValueError(f"{action} unavailable during {state.phase}")
        return state

    def push(self, seconds=None):
        """Keep the current gait through any descent. Yield before planning a rise."""
        before = self._require("push")
        c = self._cycle
        b, d = c.body, c.body.data
        duration = 60.0 if seconds is None else seconds
        if (
            not isfinite(duration)
            or duration < b.dt
            or not isclose(duration, round(duration / b.dt) * b.dt, rel_tol=0, abs_tol=1e-8)
        ):
            raise ValueError("Choose a positive duration in 0.02 s increments")
        outcome = "timeout" if seconds is None else "elapsed"
        peak = before.stone_x
        steep = None
        for _ in range(round(duration / b.dt)):
            c.step(stop_at_landing=True)
            if c.phase == "landed":
                outcome = "landed"
                break
            self._record(c.phase)
            x = float(d.qpos[13])
            if peak < STEEP_START <= x:
                steep = round(d.time - before.time_s, 8)
            peak = max(peak, x)
            if x >= 6.0:
                outcome = self._terminal = "summit"
                break
        return Result("push", outcome, before, self.observe(), peak_x=peak, steep_s=steep)

    def begin_recovery(self, gait):
        """Plan without advancing time. Use tick() to play the rise in lockstep."""
        self._require("recover")
        if gait not in GAITS:
            raise ValueError(f"Unknown gait {gait}")
        c = self._cycle
        c.search.push.select(gait)
        found = c.begin_rise()
        if found:
            c.attempt.actor.select(gait)
            self._gait = gait
        return found

    def tick(self, residual=None):
        """Continue a push or rise. A landing yields before consuming the tick.

        A normalized target offset lasts one interval and never alters a rise.
        """
        c = self._cycle
        if c.phase != "rise":
            self._require("push")
        actor = c.attempt.actor
        if residual is not None:
            residual = np.asarray(residual)
            if residual.shape != (c.body.model.nu,) or not np.isfinite(residual).all():
                raise ValueError("Expected one finite offset per actuator")
        rising = c.phase == "rise"
        actor.residual = residual
        try:
            c.step(stop_at_landing=True)
        finally:
            actor.residual = None
        if c.phase == "landed":
            return "landed"
        self._record("rise" if rising else c.phase)
        if c.body.data.qpos[13] >= 6:
            self._terminal = "summit"
            return "summit"
        return "handoff" if rising and c.phase == "push" else "elapsed"

    def recover(self, gait):
        """Choose the gait before search and execute just the verified rise."""
        before = self.observe()
        c = self._cycle
        start = perf_counter()
        found = self.begin_recovery(gait)
        planning = perf_counter() - start
        if found:
            while c.phase == "rise":
                c.step()
                self._record("rise")
        return Result(
            "recover",
            "handoff" if found else "no_plan",
            before,
            self.observe(),
            planning_s=planning,
            requested_gait=gait,
            motion=c.options[c.selected].kind if found and c.selected is not None else None,
        )

    def _advance(self, phase):
        self._cycle.attempt.climb_step()
        self._record(phase)

    def pause(self):
        """Run the original five-second balance skill without choosing a restart."""
        before = self._require("pause")
        c = self._cycle
        a, b = c.attempt, c.body
        classic, a.actor = a.actor, Pause(b)
        down = 0
        try:
            for _ in range(round(SECONDS / b.dt)):
                self._advance("pause")
                down = down + 1 if low(b) else 0
                if down >= round(0.10 / b.dt):
                    self._terminal = "fell_during_pause"
        finally:
            a.actor = classic
        self._paused = self._terminal is None
        return Result("pause", self._terminal or "paused", before, self.observe())

    def resume(self):
        """Preview the restart, then return control at the first Classic decision."""
        before = self._require("resume")
        a = self._cycle.attempt
        start = perf_counter()
        choice = resume.choose(a)
        planning = perf_counter() - start
        name = None
        if choice is None:
            self._terminal = "no_plan"
        else:
            name, knots, steps = choice
            if resume.transfer(a, knots, steps, self._advance) is None:
                self._terminal = "failed_transition"
            else:
                a.actor.enter()
                self._cycle.quiet = 0
        self._paused = False
        return Result(
            "resume",
            self._terminal or "handoff",
            before,
            self.observe(),
            planning_s=planning,
            transition=name,
        )
