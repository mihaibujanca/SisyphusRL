"""Continuous Classic climbs, Combined reversals and recovery into the next push."""

import numpy as np
from mujoco.rollout import Rollout

from .handoff import HandoffSearch
from .humanoid import low
from .motor_search import TARGET_STEPS
from .reversals import MASS, SLOPE, Attempt


class RejoinSearch(HandoffSearch):
    """Search from the actual landing, with Classic as the test of a useful rise."""

    def find(self, rng, width=168, horizon=50):
        b, d = self.body, self.body.data
        states = np.tile(np.r_[d.time, d.qpos, d.qvel], (width, 1))
        history = np.empty((width, horizon, b.model.nu))
        n = width // 8
        for t in range(horizon):
            # Include symmetric samples and neighbours of both reference poses.
            actions = rng.normal(0, 0.95, (width, b.model.nu)).clip(-1, 1)
            actions[: width // 2, 1::2] = actions[: width // 2, ::2]
            actions[:n] = rng.normal(b.contact_action, 0.12, (n, b.model.nu)).clip(-1, 1)
            actions[n : 2 * n] = rng.normal(b.standing_action, 0.23, (n, b.model.nu)).clip(-1, 1)
            history[:, t] = actions
            states = self.advance(states, actions, TARGET_STEPS)
            h = self.height(states)
            vx, vz, omega = states[:, 17:20].T
            pitch = states[:, 3]
            tilt = np.abs(np.arctan2(np.sin(pitch), np.cos(pitch)) - 0.2)
            distance = np.abs(states[:, 14] - states[:, 1] - 1.28)
            score = (
                np.minimum(h, 1.46)
                - 0.18 * tilt
                - 0.04 * vx**2
                - 0.05 * vz**2
                - 0.012 * omega**2
                - 0.22 * distance
            )
            ready = np.flatnonzero(
                (h > 1.28) & (tilt < 0.55) & (distance < 0.34) & (abs(omega) < 4)
            )
            if len(ready) and score[ready].max() > 1.0:
                top = ready[np.argsort(-score[ready])[:30]]
                for i in self.candidates(states[top]):
                    plan = history[top[i], : t + 1].repeat(TARGET_STEPS, axis=0)
                    if self.verify(plan):
                        return plan

            # Different preferences for momentum preserve alternative ways to rise.
            features = np.stack(
                (
                    np.minimum(h, 1.5),
                    states[:, 2],
                    vx,
                    vz,
                    omega,
                    score,
                    np.sin(pitch),
                    np.cos(pitch),
                    distance,
                )
            )
            weights = rng.normal(
                [0.3, 0.35, 0, 0, 0, 0.4, 0, 0, -0.05],
                [0.4, 0.4, 0.14, 0.12, 0.08, 0.35, 0.4, 0.3, 0.12],
                (width // 5, 9),
            )
            ranks = weights @ features + rng.gumbel(0, 0.04, (len(weights), width))
            parents = rng.choice(ranks.argmax(axis=1), size=width)
            states, history = states[parents], history[parents]
        return None


class Cycle:
    """One live scene. Only motor targets and body-ground grip change."""

    def __init__(
        self,
        pool,
        threads,
        seed=None,
        search_seed=0,
        search_type=RejoinSearch,
        *,
        mass=MASS,
        slope=SLOPE,
        handoff="original",
    ):
        self.attempt = Attempt("combined", seed, mass=mass, slope=slope)
        self.body = self.attempt.body
        self.grip = self.body.model.geom_friction[:, 0].copy()
        self.search = search_type(self.body, pool, threads, handoff=handoff)
        self.rng = np.random.default_rng(search_seed)
        self.phase = "push"
        self.trigger = None
        self.quiet = 0
        self.settle_steps = round(0.18 / self.body.dt)

    def catch(self):
        """Approximate rougher ground by restoring grip as the pelvis enters it."""
        b, d = self.body, self.body.data
        surfaces = self.attempt.surfaces
        friction = b.model.geom_friction[:, 0]
        depth = np.clip((0.4 - d.qpos[0]) / 0.9, 0, 1)
        friction[surfaces] = np.maximum(friction[surfaces], 0.18 + 1.32 * depth**2)
        slow = d.qpos[13] < 1.9 and d.qvel[13] > -0.3 and abs(d.qvel[0]) < 0.45
        if self.settled(slow):
            friction[:] = self.grip
            self.phase = "landed"

    def settled(self, condition):
        self.quiet = self.quiet + 1 if condition else 0
        return self.quiet >= self.settle_steps

    def plan_recovery(self):
        for _ in range(4):
            plan = self.search.find(self.rng)
            if plan is not None:
                return plan
        return None

    def step(self):
        a, d = self.attempt, self.body.data
        if self.phase == "push":
            if a.rolled_back:
                self.phase, self.trigger = "slide", "rollback"
                self.quiet = 0
            elif self.settled(low(self.body) and abs(d.qvel[0]) < 0.45 and abs(d.qvel[13]) < 0.3):
                # A fall can settle anywhere, even before the hill takes away grip.
                self.phase, self.trigger = "landed", "fall"
        if self.phase == "slide" and d.qpos[0] < 0.4:
            self.phase = "catch"
        if self.phase == "catch":
            self.catch()
        if self.phase == "landed":
            # A restored decision enters here without another physics tick.
            self.quiet = 0
            self.plan = self.plan_recovery()
            if self.plan is None:
                raise RuntimeError(f"No verified recovery from landing at {d.time:.2f} s")
            self.index = 0
            self.phase = "rise"

        if self.phase == "rise":
            self.body.advance(self.plan[self.index])
            self.index += 1
            if self.index == len(self.plan):
                a.actor.enter()
                self.trigger = None
                a.peak = 0.0
                self.phase = "push"
        elif self.phase == "push":
            a.climb_step()
        elif self.phase == "catch":
            a.actor.step()
        else:
            a.step()


def trace(cycle, seconds):
    frames, phases = [], []
    d = cycle.body.data
    for _ in range(round(seconds / cycle.body.dt)):
        cycle.step()
        frames.append(np.r_[d.time, d.qpos, d.qvel])
        phases.append(cycle.phase)
    return np.stack(frames), cycle.attempt.start, np.array(phases)


def simulate(
    seconds=44.0,
    *,
    seed=None,
    threads=6,
    search_seed=0,
    search_type=RejoinSearch,
    mass=MASS,
    slope=SLOPE,
    handoff="original",
):
    with Rollout(nthread=threads) as pool:
        cycle = Cycle(
            pool, threads, seed, search_seed, search_type, mass=mass, slope=slope, handoff=handoff
        )
        return trace(cycle, seconds)
