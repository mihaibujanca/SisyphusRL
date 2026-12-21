"""Fit two brief motor transitions by cross-entropy search with both policies frozen."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from mujoco.rollout import Rollout

from .pause import SECONDS, Pause
from .push import rollout
from .resume import targets
from .reversals import Attempt

THREADS = 6


def paused(seed, at):
    attempt = Attempt("combined", seed, mass=50)
    for _ in range(round(at / attempt.body.dt)):
        attempt.climb_step()
    classic, attempt.actor = attempt.actor, Pause(attempt.body)
    for _ in range(round(SECONDS / attempt.body.dt)):
        attempt.climb_step()
    attempt.actor = classic
    classic.enter()
    return attempt


class Batch:
    """Search on a common hill model. Replay checks the full live hill including slip."""

    def __init__(self, pool, starts, size, steps, follow):
        poses = [paused(*start) for start in starts]
        self.pool = pool
        self.body = b = poses[0].body
        self.classic = poses[0].actor.policy
        self.workers = [mujoco.MjData(b.model) for _ in range(THREADS)]
        self.count = len(poses)
        self.steps, self.follow = steps, follow
        data = [p.body.data for p in poses]
        self.start = np.tile([(d.ctrl - b.low) * 2 / (b.high - b.low) - 1 for d in data], (size, 1))
        self.state = np.tile([np.r_[d.time, d.qpos, d.qvel] for d in data], (size, 1))
        self.forces = np.tile([p.actor.forces for p in poses], (size, 1))
        w = poses[0].actor.weights
        self.weights = np.broadcast_to(w, (size * self.count, *w.shape))

    def action(self, weights, obs, time):
        tick = round(time / self.body.dt)
        if tick < self.steps:
            return targets(self.start, self.knots, tick, self.steps)
        return self.classic.action(weights, obs, (tick - self.steps) * self.body.dt)

    def simulate(self, pop):
        self.knots = pop.repeat(self.count, axis=0)
        initial = self.state, self.forces, {}
        samples = rollout(
            self.body,
            self.pool,
            self.workers,
            self,
            self.weights,
            initial,
            self.steps + self.follow,
        )
        state, loads = map(np.stack, zip(*samples))
        head = state[:, :, 2] + 0.64 * np.cos(state[:, :, 3])
        palms = (loads[:, :, [0, 3]] > 1).all(2)
        delta = state[:, :, [14, 1]] - self.state[:, [14, 1]]
        pitch = state[:, :, 3]
        return head, palms, delta, pitch


def initial_score(batch, pop):
    head, palms, delta, pitch = batch.simulate(pop)
    smooth = np.mean(np.abs(np.diff(pop, axis=1)), axis=(1, 2))
    if batch.steps == 20:
        # The shorter transition needs a score throughout the motion.
        head = np.minimum(head, 1.42)
        up = np.clip(delta.min(axis=2), -1, 1)
        return (
            (3 * head - np.abs(pitch - 0.2) + up).mean(0)
            + 0.7 * palms[batch.steps :].mean(0)
            + 0.7 * head.min(0)
            - 0.2 * smooth
        )
    tilt = np.abs(pitch - batch.state[:, 3]).max(0)
    late = delta[-1, :, 0] - delta[-51, :, 0]
    return (
        2 * head.min(0)
        + delta[-1].min(1)
        + 0.6 * palms[-50:].mean(0)
        + late
        + 0.4 * delta[:, :, 0].min(0)
        - 0.4 * tilt
        - 0.2 * smooth
    )


def refinement_score(batch, pop):
    head, palms, delta, pitch = batch.simulate(pop)
    contact = palms[-45:].mean(0)
    progress = delta[-1].min(1)
    last = delta[-1, :, 0] - delta[-51, :, 0]
    score = (
        1.5 * np.minimum(head.min(0), 1.25)
        + np.minimum(progress, 0.4)
        + 0.6 * contact
        + np.minimum(last, 0.3)
        - 0.35 * np.abs(pitch - 0.2).max(0)
        + 0.7 * delta[:, :, 0].min(0)
    )
    success = (head.min(0) > 1) & (contact > 0.55) & (last > 0.12) & (progress > -0.1)
    score = score.reshape(len(pop), batch.count)
    success = success.reshape(score.shape)
    loss = np.mean(np.diff(pop, axis=1) ** 2, (1, 2))
    return score.mean(1) + 0.7 * success.mean(1) + 0.05 * score.min(1) - 0.4 * loss


def search(batch, mean, sigma, generations, *, refine=False):
    rng = np.random.default_rng(1 if refine else 42)
    size = len(batch.state) // batch.count
    score = refinement_score if refine else initial_score
    elite, floor = (9, 0.012) if refine else (12, 0.035)
    std = np.full_like(mean, sigma)
    best = mean if refine else None
    high = -np.inf
    for _ in range(generations):
        pop = rng.normal(mean, std, size=(size, *mean.shape)).clip(-1, 1)
        pop[0] = mean
        if best is not None:
            pop[1] = best
        values = score(batch, pop)
        if values.max() > high:
            best, high = pop[values.argmax()].copy(), values.max()
        top = pop[np.argsort(-values)[:elite]]
        mean = top.mean(0)
        std = np.maximum(floor, 0.65 * std + 0.35 * top.std(0))
    print(batch.steps, "refine" if refine else "initial", high, flush=True)
    return best


def fit(pool, steps):
    short = steps == 20
    first = Batch(pool, [(180, 4)], 144, steps, 70 if short else 90)
    mean = np.linspace(first.start[0], first.body.contact_action, 3 if short else 5)[1:]
    knots = search(first, mean, 0.27 if short else 0.32, 35 if short else 18)
    if short:
        poses = [(180, 4), (180, 8), (181, 4), (216, 4), (219, 4)]
        return search(Batch(pool, poses, 64, steps, 95), knots, 0.065, 24, refine=True)
    poses = [(180, 2), (180, 4.2), (180, 4)]
    return search(Batch(pool, poses, 72, steps, 75), knots, 0.12, 16, refine=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".npz":
        parser.error("Choose a new .npz file")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with Rollout(nthread=THREADS) as pool:
        long = fit(pool, 50)
        short = fit(pool, 20)
    with args.output.open("xb") as out:
        np.savez(out, long=long, short=short)


if __name__ == "__main__":
    main()
