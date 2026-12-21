"""Refine a discovered face-down recovery for sustained pressure from the stone."""

import mujoco
import numpy as np

from .cycle import simulate
from .handoff import HandoffSearch
from .push import POLICIES


def pitch_origin(pitch):
    """Remove only complete turns accumulated before this landing."""
    return np.rint(pitch / (2 * np.pi)) * (2 * np.pi)


class LoadedRise(HandoffSearch):
    """Use a successful rise to propose slower actions from the live landing."""

    # Guide name, interval in control ticks, search seed and noise level.
    variations = (("quick", 10, 0, 0.24), ("kneeling", 8, 0, 0.24), ("brace", 10, 1, 0.18))

    def from_example(self, name, steps, seed, noise):
        with np.load(POLICIES / "rise_examples.npz") as saved:
            targets, poses = np.split(saved[name], [self.body.model.nu], axis=1)
        return self.refine(np.random.default_rng(seed), targets, poses, steps=steps, noise=noise)

    def find(self, rng, width=128, steps=14, noise=0.19, pressure=0.6):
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

        # Recorded examples already start in the first turn. Put the live
        # guide in that same frame without wrapping the motion during a rise.
        guide = np.asarray(guide)
        guide[:, 2] -= pitch_origin(d.qpos[2])
        return self.refine(
            rng,
            blocks[:, -1],
            guide,
            width=width,
            steps=steps,
            noise=noise,
            pressure=pressure,
            handoff_window=2,
        )

    def refine(
        self, rng, anchors, guide, *, width=128, steps, noise, pressure=0.5, handoff_window=4
    ):
        """Adapt motor targets to the current landing, using guide poses as soft goals."""
        b, d = self.body, self.body.data
        states = np.tile(np.r_[d.time, d.qpos, d.qvel], (width, 1))
        origin = pitch_origin(d.qpos[2])
        history = np.empty((width, len(anchors), steps, b.model.nu))
        previous = np.tile(2 * (d.ctrl - b.low) / (b.high - b.low) - 1, (width, 1))
        ramp = np.linspace(1 / steps, 1, steps)[None, :, None]
        memory = np.zeros(width)
        for t, target in enumerate(anchors):
            # Blend over the control interval instead of jumping to each new target.
            targets = rng.normal(0.55 * target + 0.45 * previous, noise)
            targets[: width // 3] = rng.normal(target, noise * 0.5, (width // 3, b.model.nu))
            targets = targets.clip(-1, 1)
            history[:, t] = previous[:, None, :] + ramp * (targets - previous)[:, None, :]
            ctrl = b.low + (history[:, t] + 1) * 0.5 * (b.high - b.low)
            path, sensors = self.pool.rollout(
                b.model, self.workers, states, ctrl.repeat(b.substeps, axis=1)
            )
            states = path[:, -1].copy()
            h = self.height(states)
            vx, vz, omega = states[:, 17:20].T
            pitch = states[:, 3] - origin
            gap = abs(states[:, 14] - states[:, 1] - 1.32)

            # Cap each physics sample so a hard slap earns little credit.
            load = np.clip(sensors[:, :, ::3].sum(2) / 45, 0, 1).mean(1)
            joint_speed_sq = np.mean(path[:, :, 20:30] ** 2, axis=(1, 2))
            cost = (
                0.055 * (vx**2 + vz**2 + 0.15 * omega**2)
                + 0.18 * states[:, 30] ** 2
                + 0.014 * joint_speed_sq
            )
            error = states[:, 1:14] - guide[t]
            error[:, 2] = pitch - guide[t][2]
            deviation = (
                4 * error[:, 1] ** 2
                + 1.6 * error[:, 2] ** 2
                + 0.65 * np.mean(error[:, 3:] ** 2, axis=1)
            )
            memory = 0.86 * memory + pressure * load - cost
            score = -deviation - 0.5 * gap - cost + memory * 0.25 + 0.18 * load + 0.22 * h

            ready = np.flatnonzero(
                (h > 1.28) & (abs(pitch - 0.28) < 0.5) & (gap < 0.27) & (abs(omega) < 3)
            )
            if len(ready) and t >= len(anchors) - handoff_window:
                top = ready[np.argsort(-score[ready])[:20]]
                for i in self.candidates(states[top]):
                    plan = history[top[i], : t + 1].reshape(-1, b.model.nu)
                    if self.verify(plan):
                        return plan.copy()

            # Keep alternatives with different poses, momentum and contact histories.
            features = np.stack(
                (h, states[:, 2], vx, vz, omega, score, pitch, gap, load, memory, deviation)
            )
            weights = rng.normal(
                [0.1, 0.1, 0, 0, 0, 0.8, 0, -0.08, 0.04, 0.01, -0.25],
                [0.32, 0.32, 0.11, 0.11, 0.08, 0.23, 0.22, 0.15, 0.13, 0.06, 0.22],
                (width // 4, len(features)),
            )
            ranks = weights @ features + rng.gumbel(0, 0.045, (len(weights), width))
            parents = rng.choice(ranks.argmax(axis=1), size=width)
            states, history = states[parents], history[parents]
            previous, memory = targets[parents], memory[parents]
        return None


def loaded_take():
    """One Combined fall, recovery and renewed climb from the saved front start."""
    return simulate(26.0, seed=0, search_seed=5, search_type=LoadedRise)
