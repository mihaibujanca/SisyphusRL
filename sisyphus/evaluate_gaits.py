"""Audit gait choice at contact, during the climb and at consecutive landings."""

import argparse
import csv
from pathlib import Path

from mujoco.rollout import Rollout

from .evaluate_climb import climb
from .evaluate_falls import Trial
from .push import STYLES


def openings(seed):
    """Keep clock and force history on a switch. Count failures before it separately."""
    for gait in STYLES:
        row = climb(seed, 50, 9, gait=gait)
        # Re-run past the usual target to see whether the stone ever turns back.
        beyond = climb(seed, 50, 9, gait=gait, summit=True) if row["outcome"] == "steep" else row
        yield dict(source=gait, target=gait, switch_s="", crest_test=beyond["outcome"], **row)

    for gait in ("braced", "stoic"):
        for source, target in (("classic", gait), (gait, "classic")):
            for t in (3.2, 3.4, 3.6, 3.8, 4.0, 4.2):
                row = climb(seed, 50, 9, gait=source, switch=(t, target))
                if row["seconds"] <= t:
                    row["outcome"] = "before_switch"
                yield dict(source=source, target=target, switch_s=t, crest_test="", **row)


class GaitTrial(Trial):
    """Start with Classic. Choose a gait at each landing or only after planning."""

    def __init__(self, pool, threads, seed, folder, order, late=False):
        super().__init__(pool, threads, seed, folder, free=True, mass=50, handoff="hold")
        self.order = order
        self.late = late

    def plan_recovery(self):
        gait = self.order[len(self.rows)]
        self.search.push.select("classic" if self.late else gait)
        plan = super().plan_recovery()
        # The next live push starts at handoff. The rise only uses the plan.
        self.attempt.actor.select(gait)
        return plan

    def attempts(self):
        for row in self.run(len(self.order)):
            gait = self.order[row["fall"] - 1]
            yield dict(gait=gait, preview="classic" if self.late else gait, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--openings", action="store_true", help="Compare starts and timed switches")
    mode.add_argument("--order", choices=tuple(STYLES), nargs="+", help="One gait per recovery")
    parser.add_argument("--late", action="store_true", help="Always plan with Classic")
    args = parser.parse_args()
    if args.openings and args.late:
        parser.error("--late requires --order")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Choose distinct non-negative seeds")
    args.folder.mkdir(parents=True, exist_ok=False)
    with Rollout(nthread=4) as pool, (args.folder / "results.csv").open("x", newline="") as out:
        writer = None
        for seed in args.seeds:
            if args.openings:
                rows = openings(seed)
            else:
                rows = GaitTrial(pool, 4, seed, args.folder, args.order, args.late).attempts()
            for row in rows:
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            out.flush()


if __name__ == "__main__":
    main()
