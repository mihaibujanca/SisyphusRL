"""Reproduce the five-second balance pause and measure its side-view silhouette."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .balance import make_policy, stable
from .humanoid import low
from .push import POLICIES
from .reversals import STEEP_START, Attempt

WEIGHTS = POLICIES / "pause_rnn.npy"
SECONDS = 5


class Pause:
    """Start a fresh recurrent balance controller on the live body."""

    def __init__(self, body):
        self.body = body
        self.policy = make_policy(body, np.load(WEIGHTS))

    def step(self):
        self.body.advance(self.policy.action(self.body.observe()))


def run(seed, at, *, film=False, resume_classic=False):
    """Continue the same Combined scene through Classic, balance and optional restart."""
    a = Attempt("combined", seed, mass=50)
    b, d = a.body, a.body.data
    if not np.isfinite(at) or at < 0:
        raise ValueError("Choose a finite, nonnegative pause time")
    ticks = round(at / b.dt)
    if not np.isclose(ticks * b.dt, at, rtol=0, atol=1e-8):
        raise ValueError("Choose a nonnegative pause time in 0.02 second steps")
    frames, phases = [], []

    def advance(phase):
        a.climb_step()
        if film:
            frames.append(np.r_[d.time, d.qpos, d.qvel])
            phases.append(phase)

    row = dict(
        seed=seed,
        at_s=at,
        status="pause",
        stone_x="",
        gesture="",
        longest_s="",
        final_gesture="",
        stable="",
        held="",
        stone_range_m="",
        fell="",
    )
    if resume_classic:
        row.update(
            outcome="missed_pause",
            direct_outcome="",
            transition="",
            transition_s="",
            classic_s="",
            progress_m="",
            both="",
        )
    down = 0
    for _ in range(ticks):
        advance("push")
        down = down + 1 if low(b) else 0
        if down >= round(0.1 / b.dt) or a.rolled_back or d.qpos[13] >= STEEP_START:
            row["status"] = "past_climb" if d.qpos[13] >= STEEP_START else "early_fall"
            return row, None

    row["stone_x"] = float(d.qpos[13])
    classic, a.actor = a.actor, Pause(b)
    head = d.geom("head").xpos
    hand = d.geom("paddle_r").xpos
    radius = b.model.geom("head").size[0]
    streak = longest = 0
    steady, stone = [], []
    fell = False
    for _ in range(round(SECONDS / b.dt)):
        advance("pause")
        # A visual overlap in the slope plane. Arms and head have separate depth.
        near = np.hypot(hand[0] - head[0], hand[2] - head[2]) <= radius
        streak = streak + 1 if near and head[2] >= 1.0 else 0
        longest = max(longest, streak)
        down = down + 1 if low(b) else 0
        fell |= down >= round(0.1 / b.dt)
        steady.append(stable(head[2] / b.standing_height, *d.qvel[:3]))
        stone.append(d.qpos[13])

    second = round(1 / b.dt)
    end_stable = not fell and all(steady[-second:])
    span = float(np.ptp(stone[-second:]))
    row.update(
        gesture=longest >= second,
        longest_s=round(longest * b.dt, 2),
        final_gesture=streak >= second,
        stable=end_stable,
        held=end_stable and span <= 0.02,
        stone_range_m=span,
        fell=fell,
    )
    a.actor = classic
    if resume_classic:
        from .resume import resume

        if fell:
            row["outcome"] = "fell_during_pause"
        else:
            row.update(resume(a, advance))
    elif film:
        classic.enter()
        for _ in range(round(2 / b.dt)):
            advance("restart")
    if not film:
        return row, None
    trace = dict(
        frames=np.stack(frames),
        phase=np.array(phases),
        start=a.start,
        seed=seed,
        mass=50,
        slope=a.slope,
        pause_s=at,
    )
    return row, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[180, *range(216, 240)])
    parser.add_argument("--times", nargs="+", type=float, default=[i / 5 for i in range(1, 51)])
    parser.add_argument(
        "--resume", action="store_true", help="Try to resume Classic after each pause"
    )
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Choose distinct nonnegative seeds")
    if len(set(args.times)) != len(args.times):
        parser.error("Choose distinct pause times")
    args.folder.mkdir(parents=True, exist_ok=False)
    with (args.folder / "timing.csv").open("x", newline="") as out:
        writer = None
        for seed in args.seeds:
            for at in args.times:
                row, _ = run(seed, at, resume_classic=args.resume)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            out.flush()
            print(seed, flush=True)


if __name__ == "__main__":
    main()
