"""Refine a discovered face-down recovery for sustained pressure from the stone."""

import mujoco
import numpy as np

from .cycle import RejoinSearch, simulate
from .push import POLICIES


class LoadedRise(RejoinSearch):
    """Use a successful rise to propose slower actions from the live landing."""

    def find(self, rng, width=128, steps=14, noise=.19, pressure=.6):
        b, d = self.body, self.body.data
        with np.load(POLICIES / "rise_front_guide.npz") as saved:
            blocks = saved["blocks"]

        # Predict the guide's poses privately. The live body only gets motor commands.
        guide = []
        mujoco.mj_copyData(self.preview.data, b.model, d)
        for block in blocks:
            for action in block:
                self.preview.advance(action)
            guide.append(self.preview.data.qpos[:13].copy())

        return self.refine(rng, blocks[:, -1], guide, width=width, steps=steps,
                           noise=noise, pressure=pressure, handoff_window=2)

    def refine(self, rng, anchors, guide, *, width=128, steps, noise, pressure=.5,
               handoff_window=4):
        """Adapt motor targets to the current landing, using guide poses as soft goals."""
        b, d = self.body, self.body.data
        states = np.tile(np.r_[d.time, d.qpos, d.qvel], (width, 1))
        history = np.empty((width, len(anchors), steps, b.model.nu))
        previous = np.tile(2*(d.ctrl - b.low)/(b.high - b.low) - 1, (width, 1))
        ramp = np.linspace(1/steps, 1, steps)[None, :, None]
        memory = np.zeros(width)
        for t, target in enumerate(anchors):
            # Blend over the control interval instead of jumping to each new target.
            targets = rng.normal(.55*target + .45*previous, noise)
            targets[:width//3] = rng.normal(target, noise*.5, (width//3, b.model.nu))
            targets = targets.clip(-1, 1)
            history[:, t] = previous[:, None, :] + ramp*(targets - previous)[:, None, :]
            ctrl = b.low + (history[:, t] + 1)*.5*(b.high - b.low)
            path, sensors = self.pool.rollout(b.model, self.workers, states,
                                              ctrl.repeat(b.substeps, axis=1))
            states = path[:, -1].copy()
            h = self.height(states)
            vx, vz, omega = states[:, 17:20].T
            pitch = states[:, 3]
            gap = abs(states[:, 14] - states[:, 1] - 1.32)

            # Cap each physics sample so a hard slap earns little credit.
            load = np.clip(sensors[:, :, ::3].sum(2)/45, 0, 1).mean(1)
            joint_speed_sq = np.mean(path[:, :, 20:30]**2, axis=(1, 2))
            cost = (.055*(vx**2 + vz**2 + .15*omega**2) + .18*states[:, 30]**2
                    + .014*joint_speed_sq)
            error = states[:, 1:14] - guide[t]
            deviation = (4*error[:, 1]**2 + 1.6*error[:, 2]**2
                         + .65*np.mean(error[:, 3:]**2, axis=1))
            memory = .86*memory + pressure*load - cost
            score = -deviation - .5*gap - cost + memory*.25 + .18*load + .22*h

            ready = np.flatnonzero((h > 1.28) & (abs(pitch - .28) < .5)
                                   & (gap < .27) & (abs(omega) < 3))
            if len(ready) and t >= len(anchors) - handoff_window:
                top = ready[np.argsort(-score[ready])[:20]]
                for i in self.candidates(states[top]):
                    plan = history[top[i], :t+1].reshape(-1, b.model.nu)
                    if self.verify(plan):
                        return plan.copy()

            # Keep alternatives with different poses, momentum and contact histories.
            features = np.stack((h, states[:, 2], vx, vz, omega, score, pitch, gap,
                                 load, memory, deviation))
            weights = rng.normal([.1, .1, 0, 0, 0, .8, 0, -.08, .04, .01, -.25],
                                 [.32, .32, .11, .11, .08, .23, .22, .15, .13, .06, .22],
                                 (width//4, len(features)))
            ranks = weights @ features + rng.gumbel(0, .045, (len(weights), width))
            parents = rng.choice(ranks.argmax(axis=1), size=width)
            states, history = states[parents], history[parents]
            previous, memory = targets[parents], memory[parents]
        return None


def loaded_take():
    """One Combined fall, recovery and renewed climb from the saved front start."""
    return simulate(26., seed=0, search_seed=5, search_type=LoadedRise)
