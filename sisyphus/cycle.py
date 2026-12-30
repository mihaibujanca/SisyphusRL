"""Continuous Classic climbs, Combined reversals and recovery into the next push."""

from copy import copy, deepcopy

import numpy as np
from mujoco.rollout import Rollout

from .choice import Motion, Preference
from .handoff import HandoffSearch
from .humanoid import low
from .motor_search import TARGET_STEPS, Sampling, pitch_origin
from .reversals import MASS, SLOPE, Attempt


class RejoinSearch(HandoffSearch):
    """Search from the actual landing, with Classic as the test of a useful rise."""

    def find(self, rng, width=168, horizon=50, *, direct=False, sampling: Sampling | None = None):
        """For a direct proposal keep track of turns since landing.

        Longer, more varied motor impulses let the body build momentum
        without making a complete rotation the shortest route to standing.
        """
        b, d = self.body, self.body.data
        states = np.tile(np.r_[d.time, d.qpos, d.qvel], (width, 1))
        n = width // 8
        origin = pitch_origin(d.qpos[2])
        steps, noise = (9, 1.3) if direct else (TARGET_STEPS, 0.95)
        if sampling is not None:
            steps, noise = sampling.steps, sampling.noise
            previous = np.tile(2 * (d.ctrl - b.low) / (b.high - b.low) - 1, (width, 1))
        history = np.empty((width, horizon, steps if sampling else 1, b.model.nu))
        tilt_cost, gap_cost = (0.25, 0.24) if direct else (0.18, 0.22)
        for t in range(horizon):
            # Include symmetric samples and neighbours of both reference poses.
            actions = rng.normal(0, noise, (width, b.model.nu)).clip(-1, 1)
            actions[: width // 2, 1::2] = actions[: width // 2, ::2]
            actions[:n] = rng.normal(b.contact_action, 0.12, (n, b.model.nu)).clip(-1, 1)
            actions[n : 2 * n] = rng.normal(b.standing_action, 0.23, (n, b.model.nu)).clip(-1, 1)
            if sampling is None:
                history[:, t, 0] = actions
                states = self.advance(states, actions, steps)
            else:
                history[:, t] = sampling.interpolate(previous, actions)
                states = self.advance_sequence(states, history[:, t])
            h = self.height(states)
            vx, vz, omega = states[:, 17:20].T
            pitch = states[:, 3]
            angle = pitch - origin if direct else np.arctan2(np.sin(pitch), np.cos(pitch))
            tilt = np.abs(angle - 0.2)
            distance = np.abs(states[:, 14] - states[:, 1] - 1.28)
            score = (
                np.minimum(h, 1.46)
                - tilt_cost * tilt
                - 0.04 * vx**2
                - 0.05 * vz**2
                - 0.012 * omega**2
                - gap_cost * distance
            )
            ready = np.flatnonzero(
                (h > 1.28) & (tilt < 0.55) & (distance < 0.34) & (abs(omega) < 4)
            )
            if len(ready) and score[ready].max() > 1.0:
                top = ready[np.argsort(-score[ready])[:30]]
                for i in self.candidates(states[top]):
                    plan = history[top[i], : t + 1].reshape(-1, b.model.nu)
                    if sampling is None:
                        plan = plan.repeat(steps, axis=0)
                    if self.verify(plan):
                        return plan.copy()

            # Different preferences for momentum preserve alternative ways to rise.
            common = (np.minimum(h, 1.5), states[:, 2], vx, vz, omega, score)
            if direct:
                features = np.stack((*common, angle, distance))
                mean = [0.42, 0.15, 0, 0, 0.03, 0.45, 0.25, -0.06]
                spread = [0.36, 0.3, 0.14, 0.12, 0.08, 0.28, 0.25, 0.19]
            else:
                features = np.stack((*common, np.sin(pitch), np.cos(pitch), distance))
                mean = [0.3, 0.35, 0, 0, 0, 0.4, 0, 0, -0.05]
                spread = [0.4, 0.4, 0.14, 0.12, 0.08, 0.35, 0.4, 0.3, 0.12]
            weights = rng.normal(mean, spread, (width // 5, len(mean)))
            ranks = weights @ features + rng.gumbel(
                0, 0.045 if direct else 0.04, (len(weights), width)
            )
            parents = rng.choice(ranks.argmax(axis=1), size=width)
            states, history = states[parents], history[parents]
            if sampling is not None:
                previous = actions[parents]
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
        recovery_trigger="settled",
        preference: Preference | None = None,
    ):
        if recovery_trigger not in ("settled", "down"):
            raise ValueError("Expected recovery_trigger='settled' or 'down'")
        self.recovery_trigger = recovery_trigger
        self.balance = None
        self.descent_steps = 0
        if preference is not None and not issubclass(search_type, RejoinSearch):
            raise ValueError("Recovery preferences require RejoinSearch")
        self.attempt = Attempt("combined", seed, mass=mass, slope=slope)
        self.body = self.attempt.body
        self.grip = self.body.model.geom_friction[:, 0].copy()
        self.search = search_type(self.body, pool, threads, handoff=handoff)
        self.rng = np.random.default_rng(search_seed)
        self.preference = preference
        if preference is not None:
            self.choice_rng = np.random.default_rng([preference.seed, seed or 0])
        self.options = []
        self.preferred = self.selected = None
        self.phase = "push"
        self.trigger = None
        self.quiet = 0
        self.settle_steps = round(0.18 / self.body.dt)

    @staticmethod
    def _rough_ground(attempt):
        """Apply the same position-dependent grip in previews and on the live hill."""
        b, d = attempt.body, attempt.body.data
        surfaces = attempt.surfaces
        friction = b.model.geom_friction[:, 0]
        depth = np.clip((0.4 - d.qpos[0]) / 0.9, 0, 1)
        friction[surfaces] = np.maximum(friction[surfaces], 0.18 + 1.32 * depth**2)

    def catch(self):
        self._rough_ground(self.attempt)
        if self.recovery_trigger == "down":
            return
        d = self.body.data
        slow = d.qpos[13] < 1.9 and d.qvel[13] > -0.3 and abs(d.qvel[0]) < 0.45
        if self.settled(slow):
            self.body.model.geom_friction[:, 0] = self.grip
            self.phase = "landed"

    def settled(self, condition):
        self.quiet = self.quiet + 1 if condition else 0
        return self.quiet >= self.settle_steps

    def _recovery_body(self):
        """Include the ongoing descent in a plan requested while grip is reduced."""
        self.descent_steps = 0
        if self.recovery_trigger != "down" or np.array_equal(
            self.body.model.geom_friction[:, 0], self.grip
        ):
            return self.body

        # The down decision can precede the rough patch. A fixed-grip preview
        # would incorrectly keep the slippery surface all the way downhill.
        # Predict two seconds of the current gait from the exact moving state.
        branch = deepcopy(self.attempt)
        self.descent_steps = round(2.0 / self.body.dt)
        self.descent_actor = copy(self.attempt.actor)
        self.descent_actor.forces = self.attempt.actor.forces.copy()
        for _ in range(self.descent_steps):
            self._rough_ground(branch)
            branch.actor.step()
        return branch.body

    def plan_recovery(self):
        body = self._recovery_body()
        search = self.search
        if body is not self.body:
            search = type(self.search)(
                body, self.search.pool, len(self.search.workers), handoff=self.search.handoff
            )
            search.push.policy = self.search.push.policy
            search.push.weights = self.search.push.weights
        for _ in range(4):
            plan = search.find(self.rng)
            if plan is not None:
                break
        if self.preference is None:
            return plan

        # The usual proposal is always eligible. A different search bias may
        # discover another route. Judge each plan by what its body actually did.
        proposals = [plan] if plan is not None else []
        for _ in range(self.preference.attempts):
            alternative = search.find(self.rng, width=256, horizon=35, direct=True)
            if alternative is not None:
                proposals.append(alternative)
        self.options = [Motion.measure(search, p) for p in proposals]
        self.preferred = self.selected = None
        if not proposals:
            return None
        self.preferred, self.selected = self.preference.choose(self.options, self.choice_rng)
        return proposals[self.selected]

    def begin_rise(self):
        """Plan from the current recovery decision without advancing the live body."""
        if self.phase != "landed":
            raise ValueError("Recovery requires a landing")
        self.quiet = 0
        self.plan = self.plan_recovery()
        if self.plan is None:
            return False
        self.balance = None
        self.index = 0
        self.phase = "rise"
        return True

    def begin_stand(self):
        """Plan a rise into independent balance, with the stone still in the scene."""
        if self.phase != "landed" or self.recovery_trigger != "down":
            raise ValueError("Standing requires a down-triggered landing")
        from .pause import Pause
        from .recovery import StandSearch

        balance = Pause(self.body)
        search = StandSearch(
            self._recovery_body(), balance.policy, self.search.pool, len(self.search.workers)
        )
        for _ in range(4):
            proposal = search.find(self.rng, horizon=50)
            if proposal is not None:
                self.plan, _ = proposal
                self.balance = balance
                self.index = 0
                self.phase = "rise"
                return True
        return False

    def step(self, *, stop_at_landing=False):
        """Advance one tick, optionally yielding at the decision before planning."""
        a, d = self.attempt, self.body.data
        # Observe before integrating. A low body takes priority over rollback,
        # even mid-slide. Never interrupt a planned rise just because it starts low.
        if (
            self.recovery_trigger == "down"
            and self.phase in ("push", "slide", "catch", "balance")
            and low(self.body)
        ):
            self.phase, self.trigger = "landed", "fall"
        if self.phase == "push":
            if a.rolled_back:
                self.phase, self.trigger = "slide", "rollback"
                self.quiet = 0
            elif self.recovery_trigger == "settled" and self.settled(
                low(self.body) and abs(d.qvel[0]) < 0.45 and abs(d.qvel[13]) < 0.3
            ):
                # A fall can settle anywhere, even before the hill takes away grip.
                self.phase, self.trigger = "landed", "fall"
        if self.phase == "slide" and d.qpos[0] < 0.4:
            self.phase = "catch"
        if self.phase == "catch":
            self.catch()
        if self.phase == "landed":
            if stop_at_landing:
                return
            if not self.begin_rise():
                raise RuntimeError(f"No verified recovery from landing at {d.time:.2f} s")

        if self.phase == "rise":
            if self.descent_steps:
                self._rough_ground(a)
                self.descent_actor.step()
                self.descent_steps -= 1
                return
            self.body.advance(self.plan[self.index])
            self.index += 1
            if self.index == len(self.plan):
                self.trigger = None
                if self.balance is not None:
                    self.phase = "balance"
                else:
                    a.actor.enter()
                    a.peak = 0.0
                    self.phase = "push"
        elif self.phase == "balance":
            self.balance.step()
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
