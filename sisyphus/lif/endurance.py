"""Run continuous matched two-wave climbs with no resets between attempts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

from mujoco.rollout import Rollout
import numpy as np

from .collect_echo import leading
from .echo import Response, advance, pair
from .world import STRIDE, ticks


def run(seed, *, folder, model, mask, steps, threads, snapshots):
    path = folder / str(seed)
    path.mkdir()
    with Rollout(nthread=threads) as pool:
        world = pair(pool, threads, seed, model.strength)
        sites = list(world.sites.values())
        pos = np.empty((1 + steps, 2))
        pos[0] = [s.body.data.qpos[13] for s in sites]
        for t in range(steps):
            if snapshots:
                for lag, target, signal in leading(world, model.strength):
                    s = sites[target]
                    if (
                        not s.terminal
                        and s.cycle.phase == "push"
                        and not s.cycle.attempt.rolled_back
                        and s.steep_time is None
                    ):
                        world.save(path / f"pulse-{world.tick + lag}-{target}.json")
            advance(world, model, mask_small=mask)
            pos[t + 1] = [s.body.data.qpos[13] for s in sites]
        np.save(path / "x.npy", pos)
        (path / "events.json").write_text(json.dumps(world.events, indent=2))
        world.save(path / "end.json")
    return (
        seed,
        round(float(pos[1:].mean()), 3),
        sum(e["kind"] == "landing" and not e.get("prelude") for e in world.events),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=6600)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--mask-small", action="store_true")
    parser.add_argument(
        "--snapshots", action="store_true", help="Save eligible pushes before each vibration"
    )
    args = parser.parse_args()
    model = Response.load(args.checkpoint)
    n = ticks(args.seconds)
    if n < STRIDE or n % STRIDE or args.pairs < 1:
        parser.error("Choose at least one pair and a positive multiple of 0.1 s")
    args.folder.mkdir(parents=True, exist_ok=False)
    (args.folder / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    task = partial(
        run,
        folder=args.folder,
        model=model,
        mask=args.mask_small,
        steps=n // STRIDE,
        threads=args.threads,
        snapshots=args.snapshots,
    )
    with ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(task, range(args.seed, args.seed + 2 * args.pairs, 2)):
            print(*record, flush=True)


if __name__ == "__main__":
    main()
