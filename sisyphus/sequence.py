"""Selected four-fall demo on the Combined hill. One uninterrupted simulation."""

from mujoco.rollout import Rollout
import numpy as np

from .cycle import Cycle, trace
from .loaded import LoadedRise
from .push import POLICIES, PushController


class Sequence(Cycle):
    """Keep the original loaded opening, then vary cadence, bracing and rise style."""

    # Examples from earlier motor searches. Each row selects a guide, interval
    # in control steps, search seed and noise level for the next landing.
    variations = (("quick", 10, 0, .24), ("kneeling", 8, 0, .24), ("brace", 10, 1, .18))
    cadence = (1.002, 1.002, .999, 1.)

    def __init__(self, pool, threads):
        super().__init__(pool, threads, seed=0, search_seed=5, search_type=LoadedRise)
        self.rises = 0
        actor = self.attempt.actor
        self.classic = actor.weights
        self.frequency = actor.policy.frequency
        low = PushController(self.body, "low").weights
        blend = .8
        self.brace = self.classic*(1 - blend) + low*blend

    def plan_recovery(self):
        if self.rises == 0:
            return self.search.find(self.rng)
        if self.rises > len(self.variations):
            raise RuntimeError("The saved sequence ends after four recoveries")
        name, steps, seed, noise = self.variations[self.rises - 1]
        with np.load(POLICIES / "rise_examples.npz") as saved:
            example = saved[name]
        targets, poses = np.split(example, [self.body.model.nu], axis=1)
        return self.search.refine(np.random.default_rng(seed), targets, poses,
                                  steps=steps, noise=noise)

    def step(self):
        a = self.attempt
        # On the third rollback he braces lower. Both policies use the same
        # readout features. Blend weights without changing the walking clock.
        if self.rises == 2 and self.phase == "push" and a.peak > 2.:
            if a.start + a.peak - self.body.data.qpos[13] > .1:
                a.actor.weights = self.brace

        previous = self.phase
        super().step()
        if previous == "rise" and self.phase == "push":
            a.actor.weights = self.classic
            a.actor.policy.frequency = self.frequency * self.cadence[self.rises]
            self.rises += 1


def sequence_take():
    with Rollout(nthread=6) as pool:
        return trace(Sequence(pool, 6), 76.)
