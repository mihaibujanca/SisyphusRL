"""Offline summaries. The policy never reads these files or the event log."""

import json
import numpy as np
from .analysis import collective, figure
from .world import DT, STRIDE, INTERVAL
from .policy import HORIZONS, targets


def anticipation(rows, seed):
    """Average strictly pre-event windows, with a circular time-shift control."""
    if not rows:
        return {}
    incoming = np.array([r["incoming"] > 0 for r in rows])
    omitted = np.array([r["omitted"] for r in rows])
    shift = np.random.default_rng(seed).integers(1, max(2, len(rows)))
    forecast = np.array([r["forecast"] or [np.nan] * len(HORIZONS) for r in rows])
    action = np.asarray([r["action"] for r in rows])
    channels = dict(
        head_m=[r["head"] for r in rows],
        lean=[np.sin(r["pitch"]) for r in rows],
        offset_norm=np.linalg.norm(action, axis=1),
        action=action,
        controls=[r["controls"] for r in rows],
    )
    stats = {}
    if np.isfinite(forecast).any():
        channels["forecast"] = forecast
        labels, valid = targets(incoming)
        stats["brier"] = {}
        for i, h in enumerate(HORIZONS):
            ok = valid[:, i].numpy() & np.isfinite(forecast[:, i])
            if ok.any():
                y = labels[:, i].numpy()[ok]
                stats["brier"][f"{h * INTERVAL:g}s"] = dict(
                    n=len(y), rate=float(y.mean()), score=float(np.mean((forecast[ok, i] - y) ** 2))
                )
    for label, mask in (
        ("real", incoming),
        ("omitted", omitted),
        ("shifted", np.roll(incoming, shift)),
    ):
        indices = np.flatnonzero(mask)
        indices = np.array(
            [
                k
                for k in indices
                if k >= 10
                and rows[k]["tick"] - rows[k - 10]["tick"] == 10 * STRIDE
                and not any(r["frozen"] for r in rows[k - 10 : k + 1])
            ],
            dtype=int,
        )
        stats[label] = dict(n=len(indices))
        if len(indices):
            windows = indices[:, None] + np.arange(-10, 0)
            for name, signal in channels.items():
                stats[label][name] = np.asarray(signal)[windows].mean(axis=0).tolist()
    return stats


def report(folder, world, rows, start, links, seed, window):
    end = world.tick
    (folder / "events.json").write_text(json.dumps(world.events, indent=2))
    (folder / "decisions.json").write_text(json.dumps(rows, allow_nan=False))
    ids = sorted({r["site"] for r in rows})
    if not ids:
        return
    time = np.arange(start, end) * DT
    size = (len(time), len(ids))
    events = np.zeros(size, bool)
    arrivals = np.zeros(size, bool)
    omitted = np.zeros(size, bool)
    height = np.full(size, np.nan)
    pairs = sorted(
        {tuple(sorted((ids.index(i), ids.index(j)))) for i, j in links if i in ids and j in ids}
    )
    for e in world.events:
        if e.get("site") not in ids or not start <= e["tick"] < end:
            continue
        masks = {"landing": events, "arrival": arrivals, "omitted": omitted}
        if e["kind"] in masks:
            masks[e["kind"]][e["tick"] - start, ids.index(e["site"])] = True
    stats = {}
    for col, i in enumerate(ids):
        site = [r for r in rows if r["site"] == i]
        for r in site:
            t = r["tick"] - start
            height[t : t + STRIDE, col] = r["stone"]
        falls = [
            e
            for e in world.events
            if e.get("site") == i and e["kind"] == "landing" and not e.get("prelude")
        ]
        stats[i] = dict(
            seconds=len(site) * INTERVAL,
            progress_m=sum(r["progress"] for r in site),
            peak_m=max(r["stone"] for r in site),
            terminal=site[-1]["terminal"] or "censored",
            opening=[e for e in falls if not e["attempt"]],
            later=[e for e in falls if e["attempt"]],
            no_plan=sum(not e["planned"] for e in falls),
            no_landing=not falls,
            unfinished_phase=site[-1]["phase"],
            handoffs=[
                e
                for e in world.events
                if e.get("site") == i and e["kind"] == "handoff" and not e.get("prelude")
            ],
            pre_event=anticipation(site, seed + i),
        )
    metrics, summary = collective(time, events, pairs, window)
    np.savez_compressed(
        folder / "population.npz",
        sites=ids,
        time=time,
        landings=events,
        incoming=arrivals,
        omitted=omitted,
        stone=height,
        **metrics,
    )
    (folder / "summary.json").write_text(
        json.dumps(dict(sites=stats, columns=ids, **summary), indent=2)
    )
    figure(
        time,
        events,
        height,
        "Stone position (m)",
        metrics,
        "Combined    /    " + ("Playback" if world.playback else "Live"),
        folder / "population.png",
        incoming=arrivals,
        omitted=omitted,
        ids=ids,
    )
    behaviour(folder, rows, world.events, ids, stats)


def film(world, path, *, columns=None):
    """Silent 25 fps side views at common simulation time, with fixed panel positions."""
    import subprocess
    import mujoco
    from ..view import side_camera
    from ..reversals import make_body

    ids = sorted(set().union(*(frame.keys() for frame in world.frames)))
    slopes = {e["site"]: e["slope"] for e in world.events if e["kind"] == "add"}
    slopes.update({i: s.slope for i, s in world.sites.items()})
    if len(set(slopes.values())) != 1:
        raise ValueError("Film requires a common slope")
    slope = next(iter(slopes.values()))
    body = make_body("combined", slope=slope)
    model, d = body.model, body.data
    model.cam_fovy[0] = 32
    columns = min(columns or 3, len(ids))
    width, height = (480, 270) if columns >= 4 else (640, 360)
    nrows = (len(ids) + columns - 1) // columns
    canvas = np.zeros((nrows * height, columns * width, 3), dtype=np.uint8)
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{columns * width}x{nrows * height}",
        "-r",
        "25",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with (
        mujoco.Renderer(model, height, width) as renderer,
        subprocess.Popen(command, stdin=subprocess.PIPE) as encoder,
    ):
        for frame in world.frames[::2]:
            canvas.fill(0)
            for k, i in enumerate(ids):
                if i not in frame:
                    continue
                d.qpos[:] = frame[i]
                mujoco.mj_forward(model, d)
                side_camera(renderer, d, slope=slope)
                y, x = divmod(k, columns)
                canvas[y * height : (y + 1) * height, x * width : (x + 1) * width] = (
                    renderer.render()
                )
            encoder.stdin.write(canvas.tobytes())
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, command)


def behaviour(folder, rows, events, ids, stats):
    """Compare local actions and forecasts around perturbations and interventions."""
    from matplotlib.figure import Figure

    changes = [
        e
        for e in events
        if e["kind"]
        in {
            "remove",
            "forget",
            "shock",
            "replace",
            "disconnect",
            "silence",
            "capacity",
            "freeze",
            "connect",
            "source",
        }
    ]
    for i in ids:
        site = [r for r in rows if r["site"] == i]
        if not any(r["forecast"] for r in site) and not any(any(r["action"]) for r in site):
            continue
        fig = Figure(figsize=(11, 6), layout="constrained")
        grid = fig.add_gridspec(2, 2)
        top = fig.add_subplot(grid[0, :])
        left = fig.add_subplot(grid[1, 0])
        right = fig.add_subplot(grid[1, 1])
        t = np.array([r["tick"] * DT for r in site])
        forecast = np.array([r["forecast"] or [np.nan] * len(HORIZONS) for r in site])
        if np.isfinite(forecast).any():
            for j, h in enumerate(HORIZONS):
                top.plot(t, forecast[:, j], lw=1, label=f"Within {h * INTERVAL:g} s")
            top.set(ylim=(-0.02, 1.05), ylabel="Forecast probability")
        else:
            top.plot(t, np.linalg.norm([r["action"] for r in site], axis=1), label="Action norm")
        for e in changes:
            if t[0] < e["tick"] * DT <= t[-1]:
                top.axvline(
                    e["tick"] * DT, color="#657382", ls="--", lw=1, label=e["kind"].capitalize()
                )
        for key, color, marker in (("incoming", "#c44c2b", "|"), ("omitted", "#754794", "x")):
            ticks = t[[bool(r[key]) for r in site]]
            top.scatter(
                ticks,
                np.full(len(ticks), 0.97),
                transform=top.get_xaxis_transform(),
                marker=marker,
                color=color,
                label=key.capitalize(),
            )
        top.legend(ncols=6, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.02))
        top.set(xlabel="Time (s)")
        for key, color in (("real", "#c44c2b"), ("omitted", "#754794"), ("shifted", "#136963")):
            data = stats[i]["pre_event"][key]
            if data["n"]:
                for ax, signal in ((left, "offset_norm"), (right, "lean")):
                    ax.plot(
                        np.arange(-10, 0) * INTERVAL,
                        data[signal],
                        color=color,
                        label=f"{key} ({data['n']})",
                    )
        for ax, label in ((left, "Mean action norm"), (right, "Mean sin(pitch)")):
            ax.set(ylabel=label, xlabel="Time before event bin (s)")
            if ax.lines:
                ax.legend(fontsize=8)
            else:
                ax.text(0.5, 0.5, "No complete windows", transform=ax.transAxes, ha="center")
        for ax in fig.axes:
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"Site {i}    /    Local behaviour", ha="left", x=0.06, weight="bold")
        fig.savefig(folder / f"behaviour-{i}.png", dpi=140)
