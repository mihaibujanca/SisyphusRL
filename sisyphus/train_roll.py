"""Transfer the low push to forward palm contact, then broaden the mass range."""

import argparse
from pathlib import Path

import mujoco
from mujoco.rollout import Rollout
import numpy as np

from .push import STYLES, PushPolicy, palm_position, push_body, rollout, trial
from .train_push import direction, score, train


def roll_score(body, start, trajectory, height, *, reach=True):
    """Credit sustained uphill palm loads near a region of the sphere."""
    m = body.model
    per_hand = -.5 * m.body("ball").mass[0] * m.opt.gravity[0]
    load = 0.
    for n, (state, forces) in enumerate(trajectory, 1):
        z, forward = palm_position(state)
        error = .5 * ((z - height) / (.12 if reach else .14)) ** 2
        if reach:
            error += .5 * ((forward - .48) / .16) ** 2
        load += np.mean(np.clip(forces[:, ::3] / per_hand, 0., 1.) * np.exp(-error), axis=1)
    progress = score(body, start, state, paired=True)
    return np.tanh(progress / (n * body.dt * (.32 if reach else .42))) * (.15 + .85 * load / n)


def fit(run, pool, threads, seed, generations):
    masses = (38, 44, 48, 52, 60)
    bodies = {mass: push_body(mass=mass) for mass in masses}
    workers = {m: [mujoco.MjData(b.model) for _ in range(threads)] for m, b in bodies.items()}
    with np.load(STYLES["low"]) as saved:
        weights = saved["weights"]
        policy = PushPolicy(bodies[38], float(saved["frequency"]))

    def simulate(batch, initial, steps, mass=38, height=.16, reach=True):
        b = bodies[mass]
        trajectory = rollout(b, pool, workers[mass], policy, batch, initial, steps)
        return roll_score(b, initial[0], trajectory, height, reach=reach)

    # Start with a broad height band. Then reward reaching forward as well.
    for name, stages, height, reach in [
        ("lift", [(100, .35, 80, .032), (200, .75, 35, .02)], .16, False),
        ("reach", [(150, .5, 50, .024)], .18, True),
    ]:
        stage = run / name
        stage.mkdir()
        weights = train(stage, lambda w, s, n: simulate(w, s, n, height=height, reach=reach),
                        np.random.default_rng(seed), bodies[38], weights, stages)

    # Mirrored candidates face identical pairs of trials. Mass is never an input.
    def update(primary, anchor, steps, level, sigma, fraction):
        noise = rng.normal(size=(16, *weights.shape))
        batch = weights + sigma * np.concatenate((noise, -noise))
        if anchor is None:
            anchor = rng.choice([m for m in masses if m < primary])
        first = trial(bodies[primary], rng, level, steps)
        second = trial(bodies[anchor], rng, 1., steps)
        scores = (fraction * simulate(batch, first, steps, primary)
                  + (1 - fraction) * simulate(batch, second, steps, anchor))
        weights[:] += direction(noise, scores, .4 * sigma)

    rng = np.random.default_rng(seed + 17)
    for mass in (44, 48, 52):
        for i in range(32):
            # Draw the anchor after the search directions for a reproducible stream.
            update(mass, None, 150, .45 if i < 15 else 1., .016, .75)
        np.save(run / f"mass_{mass}.npy", weights)
    rng = np.random.default_rng(seed + 25)
    for i in range(generations):
        update(38, 60, 200 if i < 60 else 300, 1., .012 if i < 60 else .007, .5)
        if i % 5 == 4:
            np.save(run / f"mixed_{i+1}.npy", weights)
    np.savez(run / "policy.npz", frequency=policy.frequency, weights=weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generations", type=int, default=30, help="Final mixed-mass updates")
    args = parser.parse_args()
    if args.threads < 1 or args.generations < 1:
        parser.error("Use positive threads and generations")
    args.run.mkdir(parents=True, exist_ok=False)
    with Rollout(nthread=args.threads) as pool:
        fit(args.run, pool, args.threads, args.seed, args.generations)


if __name__ == "__main__":
    main()
