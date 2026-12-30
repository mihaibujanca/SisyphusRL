"""Experimental two-path coupling and a learned causal filter on local tremors."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from mujoco.rollout import Rollout

from .world import ACTIONS, STRIDE, World, ticks

FAST = 0.03
LAG = 60
HISTORY = 16
KNOTS = 6


def features(impulse):
    """Two saturating sensitivities to the same locally measured impulse in N s."""
    x = np.asarray(impulse)
    return np.stack((np.tanh(x / 3.0), np.tanh(x / 18.0)), axis=-1)


def expand(weights):
    """Interpolate learned lag coefficients and taper to zero at the end of memory."""
    u = np.arange(HISTORY) * KNOTS / HISTORY
    i = u.astype(int)
    a = np.concatenate((weights, np.zeros_like(weights[..., :1, :, :])), axis=-3)
    return a[..., i, :, :] + (u - i)[:, None, None] * (a[..., i + 1, :, :] - a[..., i, :, :])


@dataclass(frozen=True)
class Response:
    kernel: np.ndarray
    scale: float
    strength: float

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            w = data["weights"]
            if w.shape != (KNOTS, 2, ACTIONS) or not np.isfinite(w).all():
                raise ValueError("Invalid response coefficients")
            return cls(expand(w), float(data["scale"]), float(data["strength"]))

    def action(self, signal, memory):
        """One shared filter, one buffer per site. No clock or future deliveries."""
        memory.insert(0, float(signal))
        del memory[HISTORY:]
        return np.tanh(np.einsum("tca,tc->a", self.kernel[: len(memory)], features(memory)))


def advance(world, response, *, mask_small=False):
    """The control masks small readings only. Physics and Classic still receive them."""
    if response is None:
        return world.step()
    actions = {}
    for i, site in world.sites.items():
        if site.frozen or site.terminal:
            continue
        signal = site.sensed
        if mask_small and abs(signal) < 8.0:
            signal = 0.0
        actions[i] = response.action(signal, site.memory)
    return world.step(actions, offset_scale=response.scale)


def stagger(seed):
    rng = np.random.default_rng([seed, 377])
    return int(rng.integers(530, 621)), int(rng.integers(0, 51))


def pair(pool, threads, seed, strength, *, record=False, lag=LAG):
    world = World(pool, threads, n=0, record=record)
    for i, warmup in enumerate(stagger(seed)):
        world.add(i, seed + i, warmup=warmup)
    world.network.wire([(0, 1)], FAST, ticks(0.3))
    world.network.set_echo(strength / FAST, lag)
    return world


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=6100)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--mask-small", action="store_true")
    parser.add_argument("--classic", action="store_true")
    parser.add_argument("--omit", action="store_true", help="Transmit only the fast component")
    parser.add_argument("--film", action="store_true")
    args = parser.parse_args()
    response = Response.load(args.checkpoint)
    n = ticks(args.seconds)
    if n < STRIDE or n % STRIDE:
        raise ValueError("Choose a positive multiple of 0.1 s")
    args.folder.mkdir(parents=True, exist_ok=False)
    (args.folder / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    with Rollout(nthread=args.threads) as pool:
        w = pair(
            pool, args.threads, args.seed, 0.0 if args.omit else response.strength, record=args.film
        )
        w.save(args.folder / "start.json")
        rows = []
        for _ in range(n // STRIDE):
            batch = advance(w, None if args.classic else response, mask_small=args.mask_small)
            rows.extend(batch.values())
        w.save(args.folder / "end.json")
        (args.folder / "events.json").write_text(json.dumps(w.events, indent=2))
        (args.folder / "decisions.json").write_text(json.dumps(rows, allow_nan=False))
        if args.film:
            from .report import film

            film(w, args.folder / "pair.mp4")
    print(args.folder.resolve())


if __name__ == "__main__":
    main()
