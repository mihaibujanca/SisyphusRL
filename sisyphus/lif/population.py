"""Run a frozen two-wave response on a network of continuous physical climbs."""

import argparse
import json
from pathlib import Path

from mujoco.rollout import Rollout
import numpy as np

from .echo import FAST, LAG, Response, advance
from .world import STRIDE, World, ticks


def population(
    pool,
    threads,
    model,
    *,
    n,
    seed,
    topology,
    columns=None,
    radius=1,
    stagger=12,
    gain=1,
    record=False,
):
    """Scale both waves together per edge. A zero gain keeps the graph for analysis."""
    if n < 2 or not np.isfinite(gain) or gain < 0:
        raise ValueError("Expected at least two sites and nonnegative finite gain")
    world = World(
        pool,
        threads,
        n=n,
        seed=seed,
        topology=topology,
        columns=columns,
        radius=radius,
        strength=FAST * gain,
        delay=0.3,
        stagger=stagger,
        record=record,
    )
    world.network.set_echo(model.strength / FAST, LAG)
    return world


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=7000)
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument(
        "--topology", choices=["complete", "ring", "grid", "chain", "pair"], default="complete"
    )
    parser.add_argument("--columns", type=int)
    parser.add_argument("--radius", type=int, default=1, help="Ring neighbours in each direction")
    parser.add_argument("--stagger", type=float, default=12)
    parser.add_argument(
        "--gain", type=float, default=1, help="Multiplier on both physical pulses per directed link"
    )
    parser.add_argument("--seconds", type=float, default=72)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--mask-small", action="store_true")
    parser.add_argument(
        "--record", action="store_true", help="Save 50 Hz positions for later rendering"
    )
    parser.add_argument("--film", action="store_true")
    args = parser.parse_args()
    model = Response.load(args.checkpoint)
    steps = ticks(args.seconds)
    if steps < STRIDE or steps % STRIDE:
        parser.error("Choose a positive multiple of 0.1 s")
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    with Rollout(nthread=args.threads) as pool:
        world = population(
            pool,
            args.threads,
            model,
            n=args.n,
            seed=args.seed,
            topology=args.topology,
            columns=args.columns,
            radius=args.radius,
            stagger=args.stagger,
            gain=args.gain,
            record=args.record or args.film,
        )
        world.save(folder / "start.json")
        rows = []
        for _ in range(steps // STRIDE):
            batch = advance(world, model, mask_small=args.mask_small)
            for row in batch.values():
                row["forecast"] = None
                rows.append(row)
            if world.tick % ticks(6) == 0:
                print(
                    world.tick // 50,
                    "seconds",
                    sum(e["kind"] == "landing" and not e.get("prelude") for e in world.events),
                    "landings",
                    sum(bool(s.terminal) for s in world.sites.values()),
                    "terminal",
                    flush=True,
                )
        world.save(folder / "end.json")
        if args.record:
            np.savez_compressed(
                folder / "poses.npz",
                qpos=np.array([list(frame.values()) for frame in world.frames]),
            )
        from .report import film, report

        report(folder, world, rows, 0, list(world.network.links), args.seed, 2.0)
        if args.film:
            film(world, folder / "population.mp4", columns=int(np.ceil(np.sqrt(args.n))))
    print(folder.resolve())


if __name__ == "__main__":
    main()
