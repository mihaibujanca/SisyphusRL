"""Compare complete landing cycles and clustered falls on matched physical starts."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .world import DT, ticks


def most_sites(events, width):
    """Count distinct landing sites in a sliding half-open window."""
    if width < 1:
        raise ValueError("Window must span at least one tick")
    t, i = np.nonzero(events)
    if not len(t):
        return dict(sites=0, start_s=None)
    counts = Counter()
    left = peak = 0
    start = None
    for tick, site in zip(t, i):
        counts[site] += 1
        while tick - t[left] >= width:
            counts[i[left]] -= 1
            if not counts[i[left]]:
                del counts[i[left]]
            left += 1
        if len(counts) > peak:
            peak = len(counts)
            start = float(t[left] * DT)
    return dict(sites=peak, start_s=start)


def separation(poses):
    """Report observed gaps, even if a stone later returns. Position samples end each tick."""
    far = poses[:, :, 0] - poses[:, :, 13] > 5.0
    intervals = []
    for i, series in enumerate(far.T):
        changes = np.flatnonzero(np.diff(series, prepend=False, append=False))
        for first, end in changes.reshape(-1, 2):
            intervals.append(
                dict(
                    site=i,
                    start_s=float((first + 1) * DT),
                    end_s=float(min(end + 1, len(series)) * DT),
                )
            )
    return dict(stones_behind_at_end=np.flatnonzero(far[-1]).tolist(), separation=intervals)


def timing(folder, window):
    with np.load(folder / "population.npz") as data:
        t, marks, order = (data[k] for k in ("time", "landings", "order"))
    events = json.loads((folder / "events.json").read_text())
    landings = [e for e in events if e["kind"] == "landing" and not e.get("prelude")]
    rises = [e["recovery_s"] for e in events if e["kind"] == "handoff" and not e.get("prelude")]
    stats = dict(
        landings=len(landings),
        no_landing=int((~marks.any(axis=0)).sum()),
        prelude_landings=sum(e["kind"] == "landing" and e.get("prelude", False) for e in events),
        failed_searches=sum(not e["planned"] for e in landings),
        handoffs=len(rises),
        median_rise_s=float(np.median(rises)) if rises else None,
        early=sum(e["steep_s"] is None for e in landings),
        fall_triggers=sum(e["trigger"] == "fall" for e in landings),
        window_s=window,
        busiest=most_sites(marks, ticks(window)),
        full_cycles_per_site=np.maximum(marks.sum(axis=0) - 1, 0).tolist(),
    )
    if (folder / "poses.npz").exists():
        with np.load(folder / "poses.npz") as poses:
            stats.update(separation(poses["qpos"]))
    stats["failed_at"] = [
        dict(site=e["site"], time_s=e["tick"] * DT) for e in landings if not e["planned"]
    ]
    for name, later in (("first", False), ("later", True)):
        group = [e for e in landings if bool(e["attempt"]) == later]
        stats[name] = dict(
            sides=dict(Counter(e["side"] for e in group)),
            early=sum(e["steep_s"] is None for e in group),
        )
    return t, marks, order, stats


def compare(paths, window=1.0):
    start = None
    common = None
    series = []
    for path in paths:
        states = json.loads((path / "start.json").read_text())["sites"]
        time, events, order, stats = timing(path, window)
        if start is not None and (states != start or not np.array_equal(time, series[0][0])):
            raise ValueError("Match initial site states and observation durations")
        start = states
        common = np.isfinite(order) if common is None else common & np.isfinite(order)
        series.append((time, events, order, stats))
    for _, _, order, stats in series:
        stats["overlap_s"] = float(common.sum() * DT)
        stats["matched_order"] = float(order[common].mean()) if common.any() else None
    return series, common


def plot(path, series, common, labels):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 3.8 + 2.25 * len(series)), layout="constrained")
    axes = fig.subplots(len(series) + 1, sharex=True)
    colors = ["#42628a", "#037765", "#bb513b", "#884b75"]
    n = series[0][1].shape[1]
    fig.suptitle(f"{n} climbers   /   Matched starts", x=0.06, ha="left", weight="bold")
    for k, ((time, events, order, stats), label) in enumerate(zip(series, labels)):
        ax = axes[k]
        color = colors[k % len(colors)]
        t, i = np.nonzero(events)
        for gap in stats.get("separation", []):
            ax.hlines(
                gap["site"], gap["start_s"], gap["end_s"], color="#c5cdd1", linewidth=3, zorder=1
            )
        for failed in stats["failed_at"]:
            ax.scatter(
                failed["time_s"], failed["site"], marker="x", color="#382435", s=64, zorder=3
            )
        ax.scatter(time[t], i, s=78, marker="|", color=color, zorder=2)
        ax.set(ylim=(n - 0.5, -0.5), ylabel="Climber")
        ax.set_yticks(range(0, n, max(1, n // 8)))
        ax.set_title(
            f"{label}     ·     {stats['landings']} landings, {stats['early']} before upper hill",
            loc="left",
            color=color,
            weight="bold",
        )
        if common.any():
            axes[-1].plot(time, np.where(common, order, np.nan), color=color, label=label, lw=2)
        else:
            width = ticks(1.0)
            prefix = np.vstack([np.zeros(n, int), events.cumsum(axis=0)])
            counts = (
                prefix[1:] - prefix[np.maximum(0, np.arange(1, len(time) + 1) - width)] > 0
            ).sum(axis=1)
            axes[-1].step(time, counts, where="post", color=color, label=label, lw=1.6)
    axes[-1].set(xlim=(0, time[-1] + DT), xlabel="Time (s)")
    if common.any():
        axes[-1].set(ylim=(-0.02, 1.02), ylabel="Global order")
        title = "Phase agreement during shared complete cycles"
    else:
        axes[-1].set_ylabel("Climbers")
        title = "Distinct climbers landing in the preceding second"
    axes[-1].set_title(title, loc="left", weight="bold")
    axes[-1].legend(loc="upper right", frameon=False)
    notes = ["Vertical marks show landings."]
    if any("separation" in row[-1] for row in series):
        notes.append("Grey lines show a stone over 5 m downhill of its climber.")
    if any(row[-1]["failed_at"] for row in series):
        notes.append("An × marks a failed recovery search.")
    if not common.any():
        notes.append("No shared interval for global order.")
    axes[-1].set_xlabel("Time (s)\n\n" + " ".join(notes), fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.16)
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--window", type=float, default=1)
    parser.add_argument("--labels", nargs="+")
    args = parser.parse_args()
    labels = args.labels or [p.name for p in args.runs]
    if len(labels) != len(args.runs) or len(set(labels)) != len(labels):
        parser.error("Provide one unique label per run")
    series, common = compare(args.runs, args.window)
    args.folder.mkdir(parents=True, exist_ok=False)
    (args.folder / "comparison.json").write_text(
        json.dumps({label: s[-1] for label, s in zip(labels, series)}, indent=2)
    )
    plot(args.folder / "comparison.png", series, common, labels)


if __name__ == "__main__":
    main()
