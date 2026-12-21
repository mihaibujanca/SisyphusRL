"""Measure unselected Combined falls at Classic's native cadence."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
from mujoco.rollout import Rollout

from .assess_rise import RecoveryMetrics, measures
from .choice import STYLES, Preference
from .cycle import Cycle, RejoinSearch
from .handoff import PREVIEW_SECONDS
from .loaded import LoadedRise
from .reversals import MASS, SLOPE

STATE = mujoco.mjtState.mjSTATE_INTEGRATION


def snapshot(cycle, *, kind="landing"):
    """Capture a recovery decision or a diagnostic timeout."""
    a = cycle.attempt
    b = cycle.body
    state = np.empty(mujoco.mj_stateSize(b.model, STATE))
    mujoco.mj_getState(b.model, b.data, state, STATE)
    saved = dict(
        kind=kind,
        trigger=cycle.trigger or "",
        state=state,
        rng=json.dumps(cycle.rng.bit_generator.state),
        slope=a.slope,
        mass=b.model.body("ball").mass[0],
        friction=b.model.geom_friction.copy(),
        start=a.start,
        peak=a.peak,
        steps=a.actor.steps,
        forces=a.actor.forces.copy(),
    )
    if cycle.preference is not None:
        saved.update(
            choice_seed=cycle.preference.seed,
            choice_rng=json.dumps(cycle.choice_rng.bit_generator.state),
        )
    return saved


def restore(cycle, saved):
    """Restore a Classic landing for a paired search, including solver warm start."""
    # Older SEED-FALL files predate the kind field. Traces are never restorable.
    if saved.get("kind", "landing") != "landing" or "state" not in saved:
        raise ValueError("Expected a landing snapshot, not a timeout or render trace")
    a, b = cycle.attempt, cycle.body
    if saved.get("mass", MASS) != b.model.body("ball").mass[0]:
        raise ValueError("Restore the landing with the original boulder mass")
    if saved.get("slope", SLOPE) != a.slope:
        raise ValueError("Restore the landing with the original slope")
    b.model.geom_friction[:] = saved["friction"]
    mujoco.mj_setState(b.model, b.data, saved["state"], STATE)
    mujoco.mj_forward(b.model, b.data)
    a.start, a.peak = float(saved["start"]), float(saved["peak"])
    a.actor.steps = int(saved["steps"])
    a.actor.forces[:] = saved["forces"]
    if "rng" in saved:
        cycle.rng.bit_generator.state = json.loads(str(saved["rng"]))
    if cycle.preference is not None and saved.get("choice_seed") == cycle.preference.seed:
        cycle.choice_rng.bit_generator.state = json.loads(str(saved["choice_rng"]))
    # The next step must start planning immediately, before any new physics.
    cycle.trigger = str(saved.get("trigger", "rollback")) or None
    cycle.phase, cycle.quiet = "landed", 0


def landing(body):
    m, d = body.model, body.data
    ball = m.geom("ball").id
    touching = set()
    for c in d.contact:
        if ball in c.geom:
            name = m.geom(c.geom1 if c.geom2 == ball else c.geom2).name
            if name != "floor":
                touching.add(name)
    lean = np.sin(d.qpos[2])
    side = "back" if lean < -0.7 else "front" if lean > 0.7 else "other"
    return dict(
        time_s=round(d.time, 3),
        side=side,
        head_m=round(body.head_height, 3),
        pitch=round(d.qpos[2], 3),
        contact="+".join(sorted(touching)) or "none",
    )


class MeasuredSearch(LoadedRise):
    """Count guide proposals and previews for both handoff criteria."""

    def candidates(self, states):
        self.screened += len(states)
        return super().candidates(states)

    def verify(self, plan):
        self.verified += 1
        return super().verify(plan)

    names = ("loaded", *(v[0] for v in LoadedRise.variations))

    def try_guides(self, only=None):
        # Keep the original order. A requested guide gets no fallback.
        self.screened = self.verified = 0
        plans = {}
        if only in (None, "loaded"):
            plans["loaded"] = self.find(np.random.default_rng(5))
        for name, steps, seed, noise in self.variations:
            if only in (None, name):
                plans[name] = self.from_example(name, steps, seed, noise)
        return plans


class EndTrial(Exception):
    pass


class Trial(Cycle):
    def __init__(
        self,
        pool,
        threads,
        seed,
        folder,
        free=False,
        screen=False,
        *,
        mass=MASS,
        slope=SLOPE,
        handoff="original",
        search_seed=0,
        guide=None,
        preference=None,
    ):
        if preference is not None and (not free or screen):
            raise ValueError("Preferences need unrestricted search")
        if guide is not None and (free or screen or guide not in MeasuredSearch.names):
            raise ValueError("Choose one guided recovery, unrestricted search or screening")
        self.guide = guide
        if search_seed and not free:
            raise ValueError("Only unrestricted search uses a search seed")
        super().__init__(
            pool,
            threads,
            seed,
            search_seed=search_seed,
            mass=mass,
            slope=slope,
            handoff=handoff,
            preference=preference,
            search_type=RejoinSearch if free else MeasuredSearch,
        )
        self.handoff = handoff
        self.metrics = None
        self.folder, self.seed, self.free = folder, seed, free
        self.mass = self.body.model.body("ball").mass[0]
        self.screen = screen
        self.rows = []

    def new_row(self, *, requested):
        row = dict(
            seed=self.seed,
            mass=self.mass,
            slope=self.attempt.slope,
            fall=len(self.rows) + 1,
            recovery_requested=int(requested),
            trigger=self.trigger or "",
            **landing(self.body),
        )
        if self.free:
            row.update(free="")
        else:
            row.update(screened="", verified="", loaded="", quick="", kneeling="", brace="")
        row.update(
            search_s="",
            guide="none",
            upright="",
            push="",
            rise_s="",
            progress_m="",
            palm_fraction="",
            outcome="incomplete",
        )
        if self.preference is not None:
            row.update(options="", preferred="", selected="", motion="", retreat_m="", explored="")
        if self.handoff != "original":
            row.update(handoff=self.handoff, **measures())
        self.rows.append(row)
        return row

    def plan_recovery(self):
        row = self.new_row(requested=True)
        fall = row["fall"]
        np.savez_compressed(self.folder / f"{self.seed}-{fall}.npz", **snapshot(self))
        if self.screen:
            row["outcome"] = "landing_only"
            raise EndTrial
        start = perf_counter()
        if self.free:
            plans = {"free": super().plan_recovery()}
            if self.preference is not None:
                row["options"] = json.dumps([asdict(m) for m in self.options])
                if self.selected is not None:
                    motion = self.options[self.selected]
                    row.update(
                        preferred=self.preferred,
                        selected=self.selected,
                        motion=motion.kind,
                        retreat_m=round(motion.retreat_m, 3),
                        explored=int(self.selected != self.preferred),
                    )
        else:
            plans = self.search.try_guides(self.guide)
            row.update(screened=self.search.screened, verified=self.search.verified)
        row["search_s"] = round(perf_counter() - start, 3)
        row.update({name: int(plan is not None) for name, plan in plans.items()})
        selected = next((name for name, plan in plans.items() if plan is not None), None)
        row.update(guide=selected or "none", upright=0, push=0)
        if selected is None:
            row["outcome"] = "no_plan"
            raise EndTrial
        self.metrics = RecoveryMetrics(row, original=self.handoff == "original")
        return plans[selected]

    def run(self, limit, seconds=None):
        b, d = self.body, self.body.data
        if seconds is None:
            seconds = (30 if self.handoff == "original" else 55) * limit + 10
        frames, phases = [], []
        for _ in range(round(seconds / b.dt)):
            try:
                self.step()
            except EndTrial:
                break
            frames.append(np.r_[d.time, d.qpos, d.qvel])
            phases.append(self.phase)
            if self.metrics is not None and self.metrics.update(
                b, self.attempt.actor.forces, self.phase
            ):
                outcome = self.metrics.row["outcome"]
                self.metrics = None
                if outcome not in ("steep", "push", "fell") or len(self.rows) >= limit:
                    break
        else:
            if self.metrics is not None:
                self.metrics.timeout()
            else:
                self.new_row(requested=False)["outcome"] = f"timeout_{self.phase}"
                np.savez_compressed(
                    self.folder / f"{self.seed}-timeout.npz", **snapshot(self, kind="timeout")
                )
        np.savez_compressed(
            self.folder / f"{self.seed}.npz",
            frames=frames,
            phase=phases,
            start=self.attempt.start,
            mass=self.mass,
            slope=self.attempt.slope,
            seed=self.seed,
            handoff=self.handoff,
            free=self.free,
        )
        return self.rows


def run_batch(
    folder,
    seeds,
    *,
    falls=4,
    seconds=None,
    threads=6,
    free=False,
    screen=False,
    mass=MASS,
    slope=SLOPE,
    handoff="original",
    search_seed=0,
    guide=None,
    preference=None,
):
    """Run independent starts in a fresh directory, flushing results after each one."""
    seeds = list(seeds)
    if isinstance(preference, dict):  # Re-running a saved config.json
        preference = Preference(**preference)
    options = dict(
        free=free,
        screen=screen,
        mass=mass,
        slope=slope,
        handoff=handoff,
        search_seed=search_seed,
        guide=guide,
    )
    config = dict(seeds=seeds, falls=falls, seconds=seconds, threads=threads, **options)
    if preference is not None:
        config["preference"] = asdict(preference)
        options["preference"] = preference
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    with Rollout(nthread=threads) as pool, (folder / "falls.csv").open("w", newline="") as results:
        writer = None
        for seed in seeds:
            trial = Trial(pool, threads, seed, folder, **options)
            rows = trial.run(falls, seconds)
            if writer is None:
                writer = csv.DictWriter(results, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            results.flush()
            print(seed, [(r["side"], r["guide"], r["outcome"]) for r in rows], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--mass", type=float, default=MASS, help="Boulder mass in kg (default 38)")
    parser.add_argument(
        "--slope", type=float, default=SLOPE, help="Base incline in degrees (default 9)"
    )
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument(
        "--seeds", type=int, nargs="+", help="Explicit start seeds overriding the range"
    )
    parser.add_argument(
        "--search-seed",
        type=int,
        default=0,
        help="Vary unrestricted recovery proposals independently of the starting pose",
    )
    parser.add_argument("--falls", type=int, default=4)
    parser.add_argument(
        "--handoff",
        choices=tuple(PREVIEW_SECONDS),
        default="original",
        help="Choose the preview test before observing the live climb",
    )
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seconds", type=float, help="Simulation time limit per start")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--screen", action="store_true", help="Stop at the first recovery request")
    modes.add_argument("--free", action="store_true", help="Allow the original acrobatic planner")
    modes.add_argument("--guide", choices=MeasuredSearch.names, help="Try only this recovery guide")
    modes.add_argument("--prefer", choices=STYLES, help="Rank verified rises by movement style")
    parser.add_argument(
        "--explore", type=float, help="Probability of choosing another verified plan"
    )
    parser.add_argument(
        "--choice-seed", type=int, help="Vary selection while keeping proposals fixed"
    )
    parser.add_argument(
        "--attempts", type=int, help="Extra direct searches with --prefer (default 3)"
    )
    args = parser.parse_args()
    settings = dict(explore=args.explore, seed=args.choice_seed, attempts=args.attempts)
    settings = {key: value for key, value in settings.items() if value is not None}
    if settings and not args.prefer:
        parser.error("--explore, --choice-seed and --attempts require --prefer")
    preference = None
    if args.prefer:
        try:
            preference = Preference(args.prefer, **settings)
        except ValueError as exc:
            parser.error(str(exc))
        args.free = True
    if args.search_seed < 0 or (args.search_seed and not args.free):
        parser.error("Use a non-negative --search-seed with --free or --prefer")
    seeds = args.seeds if args.seeds else range(args.start, args.start + args.count)
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        parser.error("Choose at least one distinct non-negative seed")
    if min(args.falls, args.threads) < 1:
        parser.error("Falls and threads must both be positive")
    if args.seconds is not None and (not np.isfinite(args.seconds) or args.seconds < 0.02):
        parser.error("Choose at least one control step (0.02 s)")
    if not np.isfinite(args.mass) or args.mass <= 0:
        parser.error("Choose a positive, finite boulder mass")
    if not 0 <= args.slope < 90:
        parser.error("Choose a slope from 0 to less than 90 degrees")
    run_batch(
        args.folder,
        seeds,
        falls=args.falls,
        seconds=args.seconds,
        threads=args.threads,
        mass=args.mass,
        slope=args.slope,
        handoff=args.handoff,
        search_seed=args.search_seed,
        guide=args.guide,
        preference=preference,
        free=args.free,
        screen=args.screen,
    )


if __name__ == "__main__":
    main()
