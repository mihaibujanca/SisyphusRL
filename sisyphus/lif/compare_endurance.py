"""Summarize matched continuous climbs by seed pair, keeping landing and rise counts separate."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ..reversals import STEEP_START
from .world import INTERVAL


def measure(path):
    events = json.loads((path / "events.json").read_text())
    end = json.loads((path / "end.json").read_text())
    x = np.load(path / "x.npy")
    live = [e for e in events if not e.get("prelude")]
    landings = [e for e in live if e["kind"] == "landing"]
    handoffs = [e for e in live if e["kind"] == "handoff"]
    first = [e for e in landings if e["attempt"] == 0]
    later = [e for e in landings if e["attempt"] > 0]
    counts = Counter()
    for e in landings:
        group = "first" if e["attempt"] == 0 else "later"
        counts[group + "_" + e["side"]] += 1
        counts[group + "_" + e["trigger"] + "_trigger"] += 1
        if e["steep_s"] is None:
            counts[group + "_below_upper"] += 1
            if group == "first":
                counts[f"site_{e['site']}_first_below_upper"] += 1
    counts.update(
        first=len(first),
        later=len(later),
        no_landing=2 - len({e["site"] for e in landings}),
        prelude_landings=sum(e["kind"] == "landing" and e.get("prelude", False) for e in events),
        failed_searches=sum(not e["planned"] for e in landings),
        rises=len(handoffs),
        # A rise begun during warmup is not an in-window recovery.
        matched_rises=sum(
            (e["site"], e["attempt"]) in {(v["site"], v["attempt"]) for v in handoffs}
            for e in landings
        ),
        summits=sum(e["kind"] == "summit" for e in live),
    )
    times = [e["recovery_s"] for e in handoffs]
    reached = sum(e["steep_s"] is not None for e in landings)
    for record in end["sites"].values():
        s = record["site"]
        if record["phase"] != "rise" and s["terminal"] != "no_plan":
            reached += int(s["steep_time"] is not None)
    # Include the opening attempt, which may have entered the upper section before t=0.
    metrics = dict(
        mean_x=float(x[1:].mean()),
        net=float((x[-1] - x[0]).mean()),
        upper_seconds=float((x[1:] >= STEEP_START).sum() * INTERVAL / 2),
        upper_attempts=reached,
        landings=len(landings),
        later=len(later),
        below_upper=sum(e["steep_s"] is None for e in landings),
        later_below_upper=counts["later_below_upper"],
        fall_triggers=sum(e["trigger"] == "fall" for e in landings),
    )
    return dict(counts=dict(counts), metrics=metrics, rises=times)


def summary(rows):
    counts = Counter()
    for r in rows:
        counts.update(r["counts"])
    times = [t for r in rows for t in r["rises"]]
    return dict(
        counts=dict(counts),
        median_rise_s=float(np.median(times)) if times else None,
        means={k: float(np.mean([r["metrics"][k] for r in rows])) for k in rows[0]["metrics"]},
    )


def contrast(rows, control):
    if len(rows) != len(control) or not rows:
        raise ValueError("Expected complete paired outcomes")
    ids = np.random.default_rng(42).integers(len(rows), size=(20000, len(rows)))
    results = {}
    for key in rows[0]["metrics"]:
        delta = np.array([a["metrics"][key] - b["metrics"][key] for a, b in zip(rows, control)])
        results[key] = dict(
            mean=float(delta.mean()),
            ci=np.percentile(delta[ids].mean(axis=1), [2.5, 97.5]).tolist(),
            positive=int((delta > 0).sum()),
            negative=int((delta < 0).sum()),
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("controls", nargs="+", type=Path)
    args = parser.parse_args()
    settings = None
    report = {}
    for folder in [args.candidate, *args.controls]:
        config = json.loads((folder / "config.json").read_text())
        trial = tuple(config[k] for k in ("seed", "pairs", "seconds"))
        if settings is not None and settings != trial:
            parser.error("Use matching seed ranges and durations")
        settings = trial
        seed, count, _ = trial
        rows = [measure(folder / str(i)) for i in range(seed, seed + count * 2, 2)]
        if folder == args.candidate:
            candidate = rows
        report[str(folder)] = summary(rows)
        if folder != args.candidate:
            report[str(folder)]["candidate_minus_control"] = contrast(candidate, rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
