"""Replay one recipient through its next landing, withholding only the warning reading."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

from mujoco.rollout import Rollout
import numpy as np

from .echo import Response
from .world import Site, STRIDE, ticks


def replay(site, model, tape, *, hide_at, limit, record=False):
    """Keep actual local forces fixed across branches. Stop before any new search."""
    frames = []
    first = site.body.data.qpos[13]
    for k in range(limit):
        if k % STRIDE == 0:
            action = model.action(site.sensed, site.memory)
            offset = model.scale * action.repeat(2)
            site.sensed = 0.0
        force = tape.get(k, 0.0)
        if k != hide_at:
            site.sensed += force
        event = site.advance(offset, force, stop_at_landing=True)
        if event:
            break
        if record:
            frames.append(site.body.data.qpos.copy())
    result = dict(
        landing=event.get("side"),
        trigger=event.get("trigger"),
        reached=site.steep_time is not None,
        peak=float(site.peak - first),
        elapsed_ticks=k if event.get("kind") == "landing" else k + 1,
    )
    return result, frames


def probe(path, *, model, limit, record=False):
    _, tick, site = path.stem.split("-")
    data = json.loads(path.read_text())
    events = json.loads((path.parent / "events.json").read_text())
    # Beyond the live observation window only already scheduled arrivals are known.
    start = data["tick"]
    tape = {}
    for e in events:
        if e["kind"] == "arrival" and e["site"] == int(site) and e["tick"] >= start:
            t = e["tick"] - start
            tape[t] = tape.get(t, 0.0) + e["amplitude"]
    cutoff = json.loads((path.parent / "end.json").read_text())["tick"]
    for t, arrivals in data["pending"].items():
        if int(t) >= cutoff:
            tape[int(t) - start] = sum(x for target, x, _ in arrivals if target == int(site))
    if not tape.get(int(tick) - start):
        raise ValueError(f"No recorded vibration at {path}")
    row = dict(
        seed=int(path.parent.name),
        site=int(site),
        tick=int(tick),
        attempt=data["sites"][site]["site"]["climbs"],
        warning=tape[int(tick) - start],
    )
    frames = {}
    with Rollout(nthread=1) as pool:
        for arm in ("intact", "masked"):
            s = Site.load(data["sites"][site], pool, 1)
            row[arm], frames[arm] = replay(
                s,
                model,
                tape,
                hide_at=(int(tick) - start) if arm == "masked" else None,
                limit=limit,
                record=record,
            )
    if record:
        np.savez_compressed(path.with_suffix(".npz"), **frames)
    return row


def outcome(trial):
    if trial["reached"]:
        return "upper"
    return "early" if trial["landing"] else "open"


def describe(rows):
    if not rows:
        return {"attempts": 0}
    ids = sorted({r["seed"] for r in rows})
    result = dict(attempts=len(rows), pairs=len(ids))
    for arm in ("intact", "masked"):
        result[arm] = dict(Counter(outcome(r[arm]) for r in rows))
    result["changes"] = dict(
        Counter(outcome(r["masked"]) + " to " + outcome(r["intact"]) for r in rows)
    )
    for label in ("upper", "early"):
        # An eventful pair should not control the estimate. Average within pair first.
        diffs = [
            np.mean(
                [
                    int(outcome(r["intact"]) == label) - int(outcome(r["masked"]) == label)
                    for r in rows
                    if r["seed"] == seed
                ]
            )
            for seed in ids
        ]
        means = np.random.default_rng(42).choice(diffs, (20000, len(ids))).mean(axis=1)
        result[label + "_change"] = dict(
            mean=float(np.mean(diffs)), ci=np.percentile(means, [2.5, 97.5]).tolist()
        )
    return result


def summarize(rows):
    first = {}
    for r in sorted(rows, key=lambda a: a["tick"]):
        first.setdefault((r["seed"], r["site"], r["attempt"]), r)
    return dict(
        all=describe(list(first.values())),
        opening=describe([r for r in first.values() if not r["attempt"]]),
        later=describe([r for r in first.values() if r["attempt"]]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--record", action="store_true")
    parser.add_argument(
        "--summary", type=Path, help="Also write counts for the first eligible cue per attempt"
    )
    args = parser.parse_args()
    paths = sorted(args.folder.glob("*/pulse-*.json"))
    if not paths or ticks(args.seconds) < STRIDE:
        parser.error("Provide a run with --snapshots and a positive replay duration")
    task = partial(
        probe, model=Response.load(args.checkpoint), limit=ticks(args.seconds), record=args.record
    )
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(task, paths))
    if args.summary:
        args.summary.write_text(json.dumps(summarize(rows), indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
