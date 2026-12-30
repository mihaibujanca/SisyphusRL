"""Branch two live climbs before the first vibration and compare signed stone travel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

from mujoco.rollout import Rollout
import numpy as np

from .echo import LAG, Response, advance, pair
from .world import STRIDE, World, ticks

ARMS = (
    "intact",
    "masked",
    "late",
    "classic",
    "omitted",
    "omitted_masked",
    "early",
    "early_masked",
    "pre_only",
    "pre_omitted",
)


def opening(world, model):
    if any(e.get("prelude") for e in world.events):
        return None, "landed in prelude"
    for _ in range(ticks(14) // STRIDE):
        advance(world, model)
        first = next((e for e in world.events if e["kind"] == "landing"), None)
        if first:
            break
    else:
        return None, "no landing within 14 s"
    if first["site"] != 0:
        return None, "receiver landed first"
    if not first["impulse"]:
        return None, "no momentum transfer"
    fast = first["tick"] + ticks(0.3)
    while world.tick + STRIDE <= fast:
        advance(world, model)
    c = world.sites[1].cycle
    if c.phase != "push" or c.attempt.rolled_back:
        return None, "receiver outside push"
    return fast, None


def trial(seed, *, folder, model, late):
    path = folder / str(seed)
    path.mkdir()
    with Rollout(nthread=2) as pool:
        world = pair(pool, 2, seed, model.strength)
        fast, skip = opening(world, model)
        log = dict(seed=seed, events=world.events, skip=skip)
        if skip:
            (path / "summary.json").write_text(json.dumps(log))
            return log
        start = path / "start.json"
        world.save(start)
        x = world.sites[1].body.data.qpos[13]
        due = fast + LAG
        log.update(tick=world.tick, fast=fast, results={})
        poses = {}
        for arm in ARMS:
            branch = World.load(start, pool, record=True)
            actor = late if arm == "late" else None if arm == "classic" else model
            if "omitted" in arm:
                del branch.network.pending[due]
            if arm.startswith("early"):
                branch.network.pending[due - ticks(0.6)].extend(branch.network.pending.pop(due))
            for step in range(ticks(4.1) // STRIDE):
                if arm.startswith("pre_") and step == LAG // STRIDE:
                    branch.sites[1].memory.clear()
                advance(branch, actor, mask_small=arm.endswith("masked") or arm == "late")
            q = np.array([f[1] for f in branch.frames])
            poses[arm] = q
            log["results"][arm] = dict(dx=float(q[-1, 13] - x), events=branch.events)
        for a, b, n in [
            ("intact", "omitted", due - world.tick),
            ("masked", "omitted_masked", due - world.tick),
            ("intact", "pre_only", LAG),
            ("intact", "pre_omitted", LAG),
        ]:
            np.testing.assert_array_equal(poses[a][:n], poses[b][:n])
        np.savez_compressed(path / "receiver.npz", **poses)
        (path / "summary.json").write_text(json.dumps(log))
        return log


def describe(values):
    means = np.random.default_rng(42).choice(values, (20000, len(values))).mean(axis=1)
    return dict(
        mean=float(values.mean()),
        positive=int((values > 0).sum()),
        ci=np.percentile(means, [2.5, 97.5]).tolist(),
    )


def summarize(rows):
    skips = {r["seed"]: r["skip"] for r in rows if r["skip"]}
    results = [r["results"] for r in rows if not r["skip"]]
    if not results:
        return dict(n=0, skips=skips)
    dx = {a: np.array([r[a]["dx"] for r in results]) for a in ARMS}
    gain = dx["intact"] - dx["masked"]
    dx.update(
        vs_late=dx["intact"] - dx["late"],
        vs_masked=gain,
        interaction=gain - (dx["omitted"] - dx["omitted_masked"]),
        pre_only_gain=dx["pre_only"] - dx["masked"],
    )
    return dict(n=len(results), skips=skips, stats={a: describe(v) for a, v in dx.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("late", type=Path)
    parser.add_argument("--seed", type=int, default=6100)
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    model, late = Response.load(args.prepared), Response.load(args.late)
    if (model.scale, model.strength) != (late.scale, late.strength):
        parser.error("Use matching motor limits and wave strengths")
    args.folder.mkdir(parents=True, exist_ok=False)
    run = partial(trial, folder=args.folder, model=model, late=late)
    seeds = range(args.seed, args.seed + 2 * args.pairs, 2)
    with ProcessPoolExecutor(args.workers) as cpu:
        results = summarize(list(cpu.map(run, seeds)))
    report = json.dumps(results, indent=2)
    (args.folder / "summary.json").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
