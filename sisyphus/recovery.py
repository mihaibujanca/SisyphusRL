"""Re-arm get-up after a fall. The standing test uses only body and floor."""

from copy import copy, deepcopy

import mujoco
import numpy as np

from .humanoid import grounded, low, upright
from .train_rise import TARGET_STEPS, Search


class Posture:
    """Hysteresis keeps a stumble or a jump from counting as a new recovery."""

    def __init__(self, dt):
        self.down = False
        self.count = 0
        self.fall_steps = round(0.10 / dt)
        self.rise_steps = round(0.30 / dt)

    def update(self, body):
        if self.down:
            self.count = self.count + 1 if upright(body) else 0
            if self.count >= self.rise_steps:
                self.down, self.count = False, 0
                return "up"
        else:
            self.count = self.count + 1 if low(body) else 0
            if self.count >= self.fall_steps:
                self.down, self.count = True, 0
                return "down"
        return None


class RecoverySearch(Search):
    """Predict in a private simulation. Never advance or rewind the live body."""

    def __init__(self, body, balance, pool, threads):
        super().__init__(body, deepcopy(balance), pool, threads)
        self.preview = copy(body)
        self.preview.data = mujoco.MjData(body.model)

    def check(self, actor=None, plan=None):
        """Check a feedback policy or proposed commands followed by balance."""
        b = self.preview
        self.balance.reset()
        mujoco.mj_copyData(b.data, b.model, self.body.data)
        b.data.xfrc_applied[:] = 0
        count = 0
        expected = []
        steps = round(6 / b.dt) if actor else len(plan) + round(1.2 / b.dt)
        for t in range(steps):
            obs = b.observe()
            if actor is not None:
                action = actor.action(obs)
                if action is None:
                    actor = None
            elif plan is not None and t < len(plan):
                expected.append(obs)
                action = plan[t]
            else:
                action = None
            if action is None:
                action = self.balance.action(obs)
            b.advance(action)
            count = count + 1 if upright(b) else 0
            if count >= round(0.30 / b.dt):
                return expected
        return None

    def _check_plan(self, plan):
        return self.check(plan=plan)

    def find(self, rng, width=192, horizon=34):
        """Extend promising motor commands, keeping different poses and momenta."""
        b, d = self.body, self.body.data
        states = np.tile(np.r_[d.time, d.qpos, d.qvel], (width, 1))
        history = np.empty((width, horizon, b.model.nu))
        for t in range(horizon):
            actions = rng.normal(0, 0.95, (width, b.model.nu)).clip(-1, 1)
            actions[: width // 2, 1::2] = actions[: width // 2, ::2]
            actions[: width // 8] = rng.normal(
                b.standing_action, 0.23, (width // 8, b.model.nu)
            ).clip(-1, 1)
            history[:, t] = actions
            states = self.advance(states, actions, TARGET_STEPS)
            h = self.height(states)
            vx, vz, omega = states[:, 1 + b.model.nq : 4 + b.model.nq].T
            score = np.minimum(h, b.standing_height) - 0.035 * vx**2 - 0.01 * omega**2
            high = np.flatnonzero(h >= 0.95 * b.standing_height)
            for i in high[np.argsort(-score[high])[:4]]:
                plan = history[i, : t + 1].repeat(TARGET_STEPS, axis=0)
                expected = self._check_plan(plan)
                if expected is not None:
                    return plan, expected

            features = np.stack(
                (
                    np.minimum(h, 1.5),
                    states[:, 2],
                    vx,
                    vz,
                    omega,
                    score,
                    np.sin(states[:, 3]),
                    np.cos(states[:, 3]),
                )
            )
            weights = rng.normal(
                [0.3, 0.35, 0, 0.03, 0, 0.2, 0, 0],
                [0.4, 0.4, 0.14, 0.12, 0.08, 0.2, 0.4, 0.3],
                (width // 6, 8),
            )
            ranks = weights @ features + rng.gumbel(0, 0.035, (len(weights), width))
            parents = rng.choice(ranks.argmax(axis=1), size=width)
            states, history = states[parents], history[parents]
        return None


class StandSearch(RecoverySearch):
    """Check balance in the complete scene, independently of any boulder contact."""

    def _check_plan(self, plan):
        b = self.preview
        mujoco.mj_copyData(b.data, b.model, self.body.data)
        self.balance.reset()
        for action in plan:
            b.advance(action)
        # Reject brief passes through standing. Require a supported final second.
        for step in range(round(3 / b.dt)):
            b.advance(self.balance.action(b.observe()))
            if b.head_height < 1.0:
                return None
            if step >= round(2 / b.dt) and not supported(b):
                return None
        return []  # Stand executes open loop and needs no observation targets.


def supported(body):
    return body.head_height >= 1.28 and grounded(body)


class RecoveryLoop:
    """Use the learned actor first. Optional search covers predicted failures."""

    def __init__(self, body, actors, balance, seed=0, search=None):
        self.body = body
        self.actors = actors
        self.balance = balance
        self.search = search
        self.rng = np.random.default_rng(seed)
        self.posture = Posture(body.dt)
        self.mode = "balance"
        self.elapsed = 0
        self.searches = 0

    def _select(self):
        side = "front" if np.sin(self.body.data.qpos[2]) > 0 else "back"
        self.actor = self.actors[side]
        self.mode = "learned"
        self.elapsed = 0
        if self.search is not None and self.search.check(actor=self.actor) is None:
            for _ in range(3):
                self.searches += 1
                result = self.search.find(self.rng)
                if result is not None:
                    self.plan, self.expected = result
                    self.mode = "planned"
                    break

    def step(self):
        """Run one live 20 ms step. Report transitions at the observed state."""
        b = self.body
        event = self.posture.update(b)
        if event == "up":
            self.mode = "balance"
        if event == "down":
            self._select()
        obs = b.observe()
        if self.mode == "planned" and self.elapsed < len(self.expected):
            if np.max(np.abs(obs - self.expected[self.elapsed])) > 0.01:
                self._select()
        if self.posture.down and self.mode == "balance" and self.elapsed >= round(0.6 / b.dt):
            if low(b) or self.elapsed >= round(1.5 / b.dt):
                self._select()
        if self.mode == "learned" and self.elapsed >= round(6 / b.dt):
            self._select()
        action = None
        if self.mode == "planned" and self.elapsed < len(self.plan):
            action = self.plan[self.elapsed]
        elif self.mode == "learned":
            action = self.actor.action(obs)
        if action is None:
            if self.mode != "balance":
                self.mode = "balance"
                self.elapsed = 0
                self.balance.reset()
            action = self.balance.action(obs)
        self.elapsed += 1
        b.advance(action)
        return event
