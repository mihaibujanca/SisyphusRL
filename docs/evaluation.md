# Evaluate uncurated falls

## Getting up and continuing at any pace

The 50 kg experiment keeps Classic frozen and allows backward
rolls. Compare the same 64 starts, then continue the first 12 for up to
four recoveries each. Use new output directories.

```sh
for check in stand contact hold; do
    uv run python -m sisyphus.evaluate_falls "runs/50_$check" --mass 50 --free --handoff "$check" --falls 1
done
uv run python -m sisyphus.evaluate_falls runs/50_repeat --mass 50 --free --handoff hold --count 12 --falls 4
uv run replay.py --fall-trace runs/50_repeat/100.npz
```

[The planner](../sisyphus/handoff.py) previews Classic in a copy of the
landing before choosing a recovery. All three checks remove both speed
thresholds and take the first passing proposal. The proposal generator
still looks for a useful pose near the stone.

| Handoff check | Preview before committing | Got up | Pushed 1 m | Reached the steep section |
| --- | --- | ---: | ---: | ---: |
| `stand` | One second of support | 63/64 | 8/64 | 8/64 |
| `contact` | 3.5 s of balance, palm pressure near the end | 63/64 | 29/64 | 29/64 |
| `hold` | 8 s of balance, palm pressure near the end | 63/64 | 61/64 | 61/64 |

These are first falls on seeds 100–163. One early fall never requested
recovery. The preview affects which rise gets executed. All counts come
from the live simulation. The `hold` planner accepts a retreat. Of its
61 successful climbs, 37 were still downhill of the handoff position
after 3.5 s. Median time to the first metre was 7.92 s.

- `up` requires the head to stay at least 1 m high for the first second
  after Classic takes over. For 0.30 continuous seconds in that window,
  a foot must be grounded and the head at least 1.28 m high. This allows
  a lean. The stricter `upright` flag is tracked separately.
- For `contact` and `hold`, the head must also stay at least 1 m high
  throughout the preview. Combined uphill palm force must average over
  20 N in the final 0.6 s of both the 2.7 s batch screen and the full
  preview. The optional `uphill` comparison adds positive joint progress
  to both checks used by `contact`.
- `push` records a full metre of stone progress with the pelvis following
  within 0.4 m of the stone's handoff position or farther uphill.
  `metre_s` is the first time this happens. `steep_s` measures time to
  the start of the steeper terrain at x = 4.21 m. Both clocks start at
  handoff. [The observer](../sisyphus/assess_rise.py) scores the live body. A new fall ends the observation, as does the trial time limit.
- `old_push` records the old 3.5 s test on this particular plan.
  `resumed` and `sustained` track immediate progress in the first four
  seconds and in both consecutive four-second windows, respectively.
  Each window requires net uphill movement of both pelvis and stone and
  at least one sample of combined uphill palm load above 10 N. These
  diagnostics can miss a slow recovery. None gates the live climb.

## Varying the incline

Use `--slope` in degrees to change the base incline. This rotates gravity
at constant magnitude while keeping the original starting pose relative to
the surface, the policy inputs' reference values and the extra steepening
near the crest. The summit stays level. Replays read the slope from the
trace. Older traces default to 9°.

```sh
uv run python -m sisyphus.evaluate_falls runs/grade925 --mass 50 --slope 9.25 --free --handoff hold --count 12 --falls 1 --seconds 120
uv run replay.py --fall-trace runs/grade925/102.npz
```

For the first climb alone, [evaluate_climb](../sisyphus/evaluate_climb.py)
prints one CSV row per start and the total to stderr. It stops at the
upper section, a fall, a rollback or 60 simulated seconds. The optional
`--pull-mass` applies a force along the base plane to match the downhill
gravity component of another stone. It leaves the scene mass, rotational
inertia and normal weight unchanged.

```sh
uv run --locked python -m sisyphus.evaluate_climb --mass 38 --slope 10
uv run --locked python -m sisyphus.evaluate_climb --mass 50 --slope 10 --pull-mass 38
```

Classic used the same weights and cadence throughout. A first climb
counts when the stone centre reaches the upper section (x = 4.21 m).
The return columns count starts that got there after a recovery.
First climbs use seeds 100–163. Returns use the first 12 of those seeds,
including early falls that never triggered recovery. The unrestricted
planner used the eight-second `hold` check.

| Base slope | 38 kg first | 50 kg first | 38 kg return | 50 kg return |
| --- | ---: | ---: | ---: | ---: |
| 9° | 64/64 | 63/64 | 12/12 | 12/12 |
| 9.1° | 64/64 | 63/64 | 12/12 | 12/12 |
| 9.25° | 64/64 | 61/64 | 12/12 | 9/12 |
| 9.5° | 63/64 | 20/64 | 12/12 | 1/12 |
| 9.75° | 63/64 | 0/64 | 12/12 | 0/12 |
| 10° | 62/64 | 0/64 | 12/12 | 0/12 |
| 11° | 59/64 | 0/64 | 12/12 | 0/12 |
| 12° | 0/64 | 0/64 | 0/12 | 0/12 |

With 38 kg the first climb also worked on 54/64 starts at 11.25°,
40/64 at 11.5° and 8/64 at 11.75°. At 11°, eight of the twelve first
landings were face down. All twelve resumed the climb. To replay four
consecutive forward falls from the first start, use

```sh
uv run python -m sisyphus.evaluate_falls runs/grade11 --mass 38 --slope 11 --free --handoff hold --seeds 100 --falls 4
uv run replay.py --fall-trace runs/grade11/100.npz
```

A separate diagnostic at 10° changed the downhill pull on the stone while
preserving its mass and rotational inertia. The difference in the two
stones' downhill weight components was 20.45 N. Applying that much uphill
force to the 50 kg stone brought first-climb success from 0/64 to 60/64.
Applying it downhill to the 38 kg stone took success from 62/64 to 0/64.
This implicates the load Classic can sustain. It does not establish a
physical limit for the body under other controllers.

## Original evaluation

These commands run Classic on the Combined hill at its native cadence,
with the original traction rule and no blend on rollback. Use a fresh
output folder each time.

```sh
uv run python -m sisyphus.evaluate_falls runs/guided
uv run python -m sisyphus.evaluate_falls runs/free_roll --free --count 12 --falls 1
uv run python -m sisyphus.evaluate_falls runs/opening --seeds 0
uv run replay.py --fall-trace runs/opening/0.npz
```

Use `--mass 50` for the heavier stone. The evaluator rebuilds the sphere with
the same 0.75 m radius, so rotational inertia scales with mass. The default
is 38 kg. The policies, terrain, cadence, starting seeds and push criteria
are the same at both masses. New traces and landing snapshots record the
mass. Replays assume 38 kg for older files.

```sh
uv run python -m sisyphus.evaluate_falls runs/guided50 --mass 50
uv run python -m sisyphus.evaluate_falls runs/free50 --mass 50 --free --count 12 --falls 1
uv run python -m sisyphus.evaluate_falls runs/opening50 --mass 50 --seeds 0
uv run replay.py --fall-trace runs/opening50/0.npz
```

The default batch varies the initial shoulder and elbow angles using
seeds 100 through 163. Every landing gets the same four private searches
in a fixed order (loaded, quick, kneeling, brace). Each uses its original
search parameters. The first verified plan runs in the live scene. The
trial stops after four recoveries, a failed search, a failed push or a
time limit. The `--free` comparison uses the original unrestricted search
with up to four attempts. Use `--screen --seconds 60` for a cheaper survey
that stops at the first recovery request or reports a timeout.

Read `falls.csv` with `fall == 1` for a rate per starting pose. A row is
an attempt to observe a recovery. A timeout before the decision has
`recovery_requested == 0`. Keep it in the denominator per start. Filter
to `recovery_requested == 1` to study actual landings, including failed
searches. Keep later falls separate because only successful runs reach
them. A `no_plan` stops
at the landing before any recovery actions are executed. `screened` counts
candidate states evaluated for pushing and `verified` counts full previews
attempted. `upright` requires 0.30 continuous seconds in the standing test
during recovery or the subsequent 3.5 seconds. `push` requires the head
to stay at least 1 m high over those 3.5 seconds, the stone to advance at
least 1 m, and the pelvis to follow within 0.4 m of the stone's handoff
position or farther uphill. A leaning push can miss the upright test.

Search time is wall time. Rise time is simulated time to handoff.
`palm_fraction` measures the share of recovery control ticks with combined
uphill palm load above 10 N. Contact at the decision is instantaneous.
Each seed has a render trace. Each recovery request also has a
`SEED-FALL.npz` snapshot of the MuJoCo integration state, friction, peak,
starting coordinate, Classic clock, hand forces and search RNG state. Use
[restore](../sisyphus/evaluate_falls.py) with a fresh Classic trial for paired
experiments.

## Reusing a landing

The evaluator writes `config.json`, `falls.csv`, one 50 Hz render trace
per seed, and one simulator snapshot per decision. Trace rows contain
time, 16 positions and 16 velocities. Replay `SEED.npz` for video.
Use `SEED-FALL.npz` to branch from the same landing. New snapshots carry a
`kind` field. Restore rejects timeout snapshots and render traces. Older
files lack this tag, so check the filename and decision row before loading.
New landing snapshots include the search generator state so even a later
decision can be repeated.
For older snapshots without it the new controller keeps its own search seed.

After running `runs/50_hold` above, this example branches at the first
landing. It uses the same scene dimensions and a fresh controller.

```python
import numpy as np
from mujoco.rollout import Rollout
from sisyphus.cycle import Cycle
from sisyphus.evaluate_falls import restore

with Rollout(nthread=6) as pool:
    cycle = Cycle(pool, 6, seed=100, mass=50, slope=9, handoff="hold")
    with np.load("runs/50_hold/100-1.npz") as landing:
        restore(cycle, landing)
    cycle.step()  # Plan immediately and execute one control tick.
```

For the `hold` baseline, use `fall == 1` and count `up`, `push` and `steep`
separately. A later `fell` can follow a successful first metre. A
`timeout_push` before any request has no plan to score. A `timeout_rise`
or `timeout` during observation represents a truncated trial.
