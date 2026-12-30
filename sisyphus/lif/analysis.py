"""Offline spectator measurements. Phases only exist between observed events."""

import numpy as np


def phases(time, events):
    phase = np.full(events.shape, np.nan)
    intervals = []
    for i, series in enumerate(events.T):
        indices = np.flatnonzero(series)
        intervals.append(np.diff(time[indices]).tolist())
        if len(indices) >= 2:
            s = slice(indices[0], indices[-1] + 1)
            phase[s, i] = np.interp(time[s], time[indices], np.arange(len(indices))) * 2 * np.pi
    return phase, intervals


def cascades(time, events, pairs, window):
    """Merge events close in time on neighbouring sites. Coincidence is not causation."""
    neighbours = [set() for _ in events.T]
    for i, j in pairs:
        neighbours[i].add(j)
        neighbours[j].add(i)
    groups = []
    recent = []
    for tick, site in zip(*np.nonzero(events)):
        t = time[tick]
        recent = [r for r in recent if t - r[0] <= window + 1e-10]
        touched = {g for _, other, g in recent if other in neighbours[site]}
        group = min(touched, default=len(groups))
        if not touched:
            groups.append([])
        elif len(touched) > 1:
            for old in touched - {group}:
                groups[group].extend(groups[old])
                groups[old].clear()
            recent = [(s, i, group if g in touched else g) for s, i, g in recent]
        recent.append((t, site, group))
        groups[group].append((t, int(site)))
    result = []
    for group in groups:
        if not group:
            continue
        group.sort()
        t0, first = group[0]
        duration = group[-1][0] - t0
        distances = {first: 0}
        queue = [first]
        for i in queue:
            for j in neighbours[i] - distances.keys():
                distances[j] = distances[i] + 1
                queue.append(j)
        reach = max(distances[i] for _, i in group)
        result.append(
            dict(
                start_s=t0,
                duration_s=duration,
                size=len(group),
                sites=len(set(i for _, i in group)),
                reach=reach,
                hops_per_s=reach / duration if duration else None,
            )
        )
    return result


def clusters(phase, pairs):
    """Track connected regions within 45 degrees. Label each by its lowest index."""
    labels = np.full(phase.shape, -1, dtype=int)
    if not pairs:
        return labels
    i, j = np.array(pairs).T
    joined = np.cos(phase[:, j] - phase[:, i]) >= np.sqrt(0.5)
    # Rebuild only when the edge mask changes.
    boundaries = np.r_[0, 1 + np.flatnonzero(np.any(joined[1:] != joined[:-1], axis=1)), len(phase)]
    for start, end in zip(boundaries, boundaries[1:]):
        groups = np.arange(phase.shape[1])
        for a, b in np.asarray(pairs)[joined[start]]:
            lo, hi = sorted((groups[a], groups[b]))
            groups[groups == hi] = lo
        labels[start:end] = groups
    labels[~np.isfinite(phase)] = -1
    return labels


def collective(time, events, pairs, window):
    phase, intervals = phases(time, events)
    z = np.exp(1j * phase)
    order = np.abs(z.mean(axis=1))
    adjacent = np.full_like(time, np.nan, dtype=float)
    locking = []
    if pairs:
        i, j = np.array(pairs).T
        delta = z[:, j] * z[:, i].conj()
        adjacent[:] = delta.real.mean(axis=1)
        for (a, b), d in zip(pairs, delta.T):
            valid = d[np.isfinite(d)]
            if len(valid):
                locking.append(
                    dict(
                        edge=[a, b],
                        samples=len(valid),
                        lag_rad=float(np.angle(valid.mean())),
                        plv=abs(valid.mean()),
                    )
                )

    def average(values):
        valid = values[np.isfinite(values)]
        return float(valid.mean()) if valid.size else None

    return dict(phase=phase, order=order, adjacent=adjacent, clusters=clusters(phase, pairs)), dict(
        intervals_s=intervals,
        mean_order=average(order),
        mean_adjacent_cos=average(adjacent),
        edges=locking,
        cascade_window_s=window,
        cascades=cascades(time, events, pairs, window),
    )


def figure(
    time, events, series, label, metrics, title, path, *, incoming=None, omitted=None, ids=None
):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(11, 7), layout="constrained")
    raster, lines, order = fig.subplots(3, sharex=True, height_ratios=(1.5, 1, 1))
    fig.suptitle(title, ha="left", x=0.06, weight="bold")

    def marks(mask, marker, color, name):
        t, i = np.nonzero(mask)
        raster.scatter(time[t], i, s=55, marker=marker, color=color, label=name)

    marks(events, "|", "#132d42", "Spike" if incoming is None else "Landing")
    if incoming is not None:
        marks(incoming, ".", "#c44c2b", "Incoming")
        marks(omitted, "x", "#8c6bac", "Omitted")
        raster.legend(ncols=3, loc="upper right", bbox_to_anchor=(1, 1.28))
    raster.set(ylim=(-0.5, events.shape[1] - 0.5), ylabel="Site")
    if ids is not None and len(ids) <= 20:
        raster.set_yticks(range(len(ids)), ids)
    else:
        raster.yaxis.set_major_locator(MaxNLocator(integer=True))
    for k in range(min(4, series.shape[1])):
        lines.plot(time, series[:, k], lw=1, label=f"Site {ids[k] if ids is not None else k}")
    lines.set_ylabel(label)
    lines.legend(ncols=4, fontsize=8, loc="upper right")
    order.plot(time, metrics["order"], label="Global order", color="#136963")
    order.plot(time, metrics["adjacent"], label="Neighbour cosine", color="#bd5529")
    order.set(
        ylim=(-1.08, 1.08), xlabel="Time (s)", ylabel="Phase agreement", xlim=(time[0], time[-1])
    )
    if not np.isfinite(metrics["order"]).any():
        order.text(
            0.5, 0.5, "No overlapping complete cycles", transform=order.transAxes, ha="center"
        )
    elif events.shape[1] == 1:
        order.text(0.5, 0.5, "One site", transform=order.transAxes, ha="center")
    else:
        order.legend(ncols=2, fontsize=8, loc="lower right")
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.16)
    fig.savefig(path, dpi=150)
