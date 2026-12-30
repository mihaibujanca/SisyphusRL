"""One Heavy climber, one downhill load on a free stone, three trigger comparisons."""

import argparse
import csv
from pathlib import Path

from mujoco.rollout import Rollout
import numpy as np

from .evaluate_falls import landing
from .humanoid import low
from .motor import Motor
from .recovery import supported


def trial(pool, threads, seed, mode, *, record=False):
    """The late arm tests the new trigger on an already stranded body."""
    if mode not in ("settled", "down", "stranded"):
        raise ValueError(mode)
    motor = Motor(
        pool,
        threads,
        seed=seed,
        record=record,
        recovery_trigger="down" if mode == "down" else "settled",
    )
    cycle = motor._cycle
    b = cycle.body
    d = b.data
    row = dict(
        seed=seed,
        mode=mode,
        first_down_s=None,
        request_s=None,
        side=None,
        body_vx=None,
        stone_vx=None,
        stone_ahead_m=None,
        rise_s=None,
        balance_s=None,
        held=None,
        final_head_m=None,
        final_stone_ahead_m=None,
        outcome="missed_trigger",
    )
    for step in range(round(8 / b.dt)):
        if low(b) and row["first_down_s"] is None:
            row["first_down_s"] = round(d.time, 2)
        if mode == "stranded" and step == round(4 / b.dt):
            # Test a change of decision rule only. Do not edit the physical state.
            if d.qpos[0] - d.qpos[13] < 3:
                row["outcome"] = "not_stranded"
                break
            cycle.recovery_trigger = "down"
        # Deliberately severe stress case. Push the stone itself for 100 ms.
        d.qfrc_applied[13] = -6000.0 if round(1 / b.dt) <= step < round(1.1 / b.dt) else 0.0
        try:
            event = motor.tick()
        finally:
            d.qfrc_applied[13] = 0.0
        if event != "landed":
            continue
        state = motor.observe()
        row.update(
            request_s=state.time_s,
            side=landing(b)["side"],
            body_vx=state.body_vx,
            stone_vx=state.stone_vx,
            stone_ahead_m=state.stone_x - state.body_x,
        )
        if mode == "settled":
            row["outcome"] = "triggered"
            break
        if mode == "stranded" and cycle.recovery_trigger != "down":
            row["outcome"] = "not_stranded"
            break
        rise = motor.stand()
        if rise.outcome == "no_plan":
            row["outcome"] = "no_plan"
            break
        row["rise_s"] = rise.seconds
        hold = []
        steps = round(5 / b.dt)
        for _ in range(steps):
            if motor.tick() == "landed":
                break
            hold.append(supported(b))
        row["balance_s"] = round(len(hold) * b.dt, 2)
        row["held"] = len(hold) == steps and all(hold[-round(1 / b.dt) :])
        row["outcome"] = "held" if row["held"] else "fell" if len(hold) < steps else "unsupported"
        break
    row.update(final_head_m=b.head_height, final_stone_ahead_m=float(d.qpos[13] - d.qpos[0]))
    return row, motor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 112)))
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    with (
        Rollout(nthread=args.threads) as pool,
        (args.folder / "results.csv").open("w", newline="") as out,
    ):
        writer = None
        for seed in args.seeds:
            for mode in ("settled", "down", "stranded"):
                row, motor = trial(pool, args.threads, seed, mode, record=args.record)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                out.flush()
                if args.record:
                    np.savez_compressed(args.folder / f"{seed}-{mode}.npz", **motor.trace())
                print(seed, mode, row["outcome"], row["request_s"], row["rise_s"], flush=True)


if __name__ == "__main__":
    main()
