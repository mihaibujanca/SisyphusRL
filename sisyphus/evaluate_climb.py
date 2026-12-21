"""Measure the first climb before any recovery decisions, one CSV row per start."""

import argparse
import csv
import math
import sys

from .humanoid import low
from .reversals import MASS, SLOPE, STEEP_START, Attempt


def climb(seed, mass, slope, pull_mass=None, *, gait="classic", switch=None, summit=False):
    """Run from contact. An optional (time, gait) switch keeps the live clock."""
    attempt = Attempt("combined", seed, mass=mass, slope=slope)
    if gait != "classic":
        attempt.actor.select(gait)
    body = attempt.body
    d = body.data
    force = 0.0
    if pull_mass is not None:
        if not math.isfinite(pull_mass) or pull_mass <= 0:
            raise ValueError("Equivalent mass must be positive and finite")
        force = (pull_mass - mass) * body.model.opt.gravity[0]
        d.qfrc_applied[body.model.joint("ball_x").dofadr[0]] = force

    down = 0
    peak = 0.0
    end = "timeout"
    switch_tick = round(switch[0] / body.dt) if switch else None
    for tick in range(round(60 / body.dt)):
        if tick == switch_tick:
            attempt.actor.select(switch[1])
        attempt.climb_step()
        peak = max(peak, d.qpos[13] - attempt.start)
        down = down + 1 if low(body) else 0
        if d.qpos[13] >= (6.0 if summit else STEEP_START):
            end = "summit" if summit else "steep"
            break
        if down >= round(0.10 / body.dt):
            end = "fall"
            break
        if attempt.rolled_back:
            end = "rollback"
            break
    return dict(
        seed=seed,
        mass=mass,
        slope=slope,
        force_N=force,
        peak_m=peak,
        seconds=round(d.time, 3),
        outcome=end,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mass", type=float, default=MASS)
    parser.add_argument("--slope", type=float, default=SLOPE, help="Base angle in degrees")
    parser.add_argument(
        "--pull-mass", type=float, help="Match the downhill pull of this mass in kg"
    )
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    if args.start < 0 or args.count < 1:
        parser.error("Choose a non-negative seed and a positive count")
    writer = None
    successes = 0
    for seed in range(args.start, args.start + args.count):
        row = climb(seed, args.mass, args.slope, args.pull_mass)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row)
            writer.writeheader()
        writer.writerow(row)
        successes += row["outcome"] == "steep"
    print(f"Reached upper section on {successes}/{args.count} starts", file=sys.stderr)


if __name__ == "__main__":
    main()
