"""Collect later pushes just before incoming vibrations for endurance training."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

from mujoco.rollout import Rollout
import numpy as np

from .echo import FAST, LAG, Response, advance, pair
from .world import STRIDE, ticks


def leading(world, strength):
    """Locate physical inputs for offline sampling. No preview reaches the controller."""
    for lag in range(STRIDE):
        t = world.tick + lag
        for target, signal, source in world.network.pending.get(t, ()):
            if any(
                j == target and i == source and np.isclose(x, signal * strength / FAST)
                for j, x, i in world.network.pending.get(t + LAG, ())
            ):
                yield lag, target, signal


def collect(seed, *, model, steps, threads):
    data = []
    with Rollout(nthread=threads) as pool:
        world = pair(pool, threads, seed, model.strength)
        for _ in range(steps):
            for lag, target, signal in leading(world, model.strength):
                t = world.tick + lag
                s = world.sites[target]
                c = s.cycle
                if not s.climbs or s.terminal or c.phase != "push" or c.attempt.rolled_back:
                    continue
                if s.sensed or any(s.memory):
                    continue
                d = s.body.data
                a = c.attempt.actor
                data.append(
                    (
                        np.r_[d.time, d.qpos, d.qvel],
                        a.forces.copy(),
                        a.steps,
                        lag,
                        signal / FAST,
                        dict(seed=seed, site=target, attempt=s.climbs, tick=t),
                    )
                )
            advance(world, model)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=6300)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=46)
    args = parser.parse_args()
    model = Response.load(args.checkpoint)
    args.folder.mkdir(parents=True, exist_ok=False)
    (args.folder / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    task = partial(collect, model=model, steps=ticks(args.seconds) // STRIDE, threads=args.threads)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(task, range(args.seed, args.seed + 2 * args.pairs, 2)):
            rows.extend(record)
            print(len(rows), flush=True)
    if not rows:
        raise ValueError("No later pushes found")
    *arrays, records = zip(*rows)
    np.savez(args.folder / "samples.npz", *arrays)
    (args.folder / "starts.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
