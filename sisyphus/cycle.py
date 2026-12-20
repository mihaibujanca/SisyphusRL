"""Continuous Classic climbs, Combined reversals and recovery into the next push."""

from copy import copy

import mujoco
from mujoco.rollout import Rollout
import numpy as np

from .motor_search import MotorSearch, TARGET_STEPS
from .push import PushController, rollout
from .reversals import Attempt


class RejoinSearch(MotorSearch):
    """Search from the actual landing, with Classic as the test of a useful rise."""

    def __init__(self, body, pool, threads):
        super().__init__(body, pool, threads)
        self.preview = copy(body)
        self.preview.data = mujoco.MjData(body.model)
        self.push = PushController(self.preview, "classic")

    def candidates(self, states):
        """Cheap parallel screen for progress, sustained palm load and head height."""
        initial = states, np.zeros((len(states), 6)), {}
        trials = rollout(self.body, self.pool, self.workers, self.push.policy,
                         self.push.weights, initial, 135)
        history = np.stack([np.c_[self.height(s), s[:, 1], s[:, 14], f[:, 0] + f[:, 3]]
                            for s, f in trials])
        head, pelvis, stone, load = history.transpose(2, 0, 1)
        progress = np.minimum(stone[-1] - states[:, 14], pelvis[-1] - states[:, 1])
        good = ((head.min(axis=0) > 1.) & (load[-30:].mean(axis=0) > 20)
                & (progress > .55) & (stone[-1] > stone[-40] + .16))
        return np.flatnonzero(good)[np.argsort(-progress[good])]

    def verify(self, plan):
        """Replay with the actual solver state and contact readings before committing."""
        b = self.preview
        mujoco.mj_copyData(b.data, b.model, self.body.data)
        for action in plan:
            b.advance(action)
        start = b.data.qpos[13]
        self.push.enter()
        for _ in range(round(3.5 / b.dt)):
            self.push.step()
            if b.head_height < 1.:
                return False
        return b.data.qpos[13] > start + 1. and b.data.qpos[0] > start - .4

    def find(self, rng, width=168, horizon=50):
        b, d = self.body, self.body.data
        states = np.tile(np.r_[d.time, d.qpos, d.qvel], (width, 1))
        history = np.empty((width, horizon, b.model.nu))
        n = width // 8
        for t in range(horizon):
            # Include symmetric samples and neighbours of both reference poses.
            actions = rng.normal(0, .95, (width, b.model.nu)).clip(-1, 1)
            actions[:width//2, 1::2] = actions[:width//2, ::2]
            actions[:n] = rng.normal(b.contact_action, .12, (n, b.model.nu)).clip(-1, 1)
            actions[n:2*n] = rng.normal(b.standing_action, .23, (n, b.model.nu)).clip(-1, 1)
            history[:, t] = actions
            states = self.advance(states, actions, TARGET_STEPS)
            h = self.height(states)
            vx, vz, omega = states[:, 17:20].T
            pitch = states[:, 3]
            tilt = np.abs(np.arctan2(np.sin(pitch), np.cos(pitch)) - .2)
            distance = np.abs(states[:, 14] - states[:, 1] - 1.28)
            score = (np.minimum(h, 1.46) - .18*tilt - .04*vx**2 - .05*vz**2
                     - .012*omega**2 - .22*distance)
            ready = np.flatnonzero((h > 1.28) & (tilt < .55) & (distance < .34)
                                   & (abs(omega) < 4))
            if len(ready) and score[ready].max() > 1.:
                top = ready[np.argsort(-score[ready])[:30]]
                for i in self.candidates(states[top]):
                    plan = history[top[i], :t+1].repeat(TARGET_STEPS, axis=0)
                    if self.verify(plan):
                        return plan

            # Different preferences for momentum preserve alternative ways to rise.
            features = np.stack((np.minimum(h, 1.5), states[:, 2], vx, vz, omega, score,
                                 np.sin(pitch), np.cos(pitch), distance))
            weights = rng.normal([.3, .35, 0, 0, 0, .4, 0, 0, -.05],
                                 [.4, .4, .14, .12, .08, .35, .4, .3, .12], (width//5, 9))
            ranks = weights @ features + rng.gumbel(0, .04, (len(weights), width))
            parents = rng.choice(ranks.argmax(axis=1), size=width)
            states, history = states[parents], history[parents]
        return None


class Cycle:
    """One live scene. Only motor targets and body-ground grip change."""

    def __init__(self, pool, threads, seed=None, search_seed=0, search_type=RejoinSearch):
        self.attempt = Attempt("combined", seed)
        self.body = self.attempt.body
        self.grip = self.body.model.geom_friction[:, 0].copy()
        self.search = search_type(self.body, pool, threads)
        self.rng = np.random.default_rng(search_seed)
        self.phase = "push"
        self.quiet = 0

    def catch(self):
        """Approximate rougher ground by restoring grip as the pelvis enters it."""
        b, d = self.body, self.body.data
        surfaces = self.attempt.surfaces
        friction = b.model.geom_friction[:, 0]
        depth = np.clip((.4 - d.qpos[0]) / .9, 0, 1)
        friction[surfaces] = np.maximum(friction[surfaces], .18 + 1.32 * depth**2)
        slow = d.qpos[13] < 1.9 and d.qvel[13] > -.3 and abs(d.qvel[0]) < .45
        self.quiet = self.quiet + 1 if slow else 0
        if self.quiet < round(.18 / b.dt):
            return
        friction[:] = self.grip
        self.quiet = 0
        self.plan = self.plan_recovery()
        if self.plan is None:
            raise RuntimeError(f"No verified recovery from landing at {d.time:.2f} s")
        self.index = 0
        self.phase = "rise"

    def plan_recovery(self):
        for _ in range(4):
            plan = self.search.find(self.rng)
            if plan is not None:
                return plan
        return None

    def step(self):
        a, d = self.attempt, self.body.data
        if self.phase == "push" and a.peak > 2. and d.qpos[13] < a.start + a.peak - .33:
            self.phase = "slide"
        if self.phase == "slide" and d.qpos[0] < .4:
            self.phase = "catch"
        if self.phase == "catch":
            self.catch()

        if self.phase == "rise":
            self.body.advance(self.plan[self.index])
            self.index += 1
            if self.index == len(self.plan):
                a.actor.enter()
                a.peak = 0.
                self.phase = "push"
        elif self.phase == "catch" or (self.phase == "push" and d.qpos[13] < 3.):
            # Re-arm slip only on the upper hill, even if recovery took us below x=0.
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


def simulate(seconds=44., *, seed=None, threads=6, search_seed=0, search_type=RejoinSearch):
    with Rollout(nthread=threads) as pool:
        cycle = Cycle(pool, threads, seed, search_seed, search_type)
        return trace(cycle, seconds)
