# Does the warning still help after a fall?

This follows the [two-wave experiment](echo.md). We kept the two bodies,
Classic weights, servo limits, hill, planner and two physical pulses fixed.
The filter still sees only its local pulse history. Both climbers use the
same learned coefficients and keep separate memories. The changes here
are to the training examples and what counts as a useful push.

## Training

The short test ended while some pushes were about to fail. We extended
the private previews from 4.1 to 8.6 seconds. They still use fixed grip
and stop scoring a successful push at the upper hill (stone x ≥ 4.21 m).
A point 0.55 m along the torso falling below 0.95 m first counts as a
loss of support for training. The live test uses the simulator's actual
landing and recovery events.

The training score adds peak uphill travel (capped at the upper hill),
a 1.25 bonus for getting there and half the mean displacement, then
subtracts 0.65 for loss of support. For the mean, samples following
success retain the distance to the upper hill. Samples from loss of
support onward count as −0.5 m. No pose or specific timing is rewarded.
Full recovery planning is expensive, so the search scores individual
pushes. Each live evaluation includes every recovery.

1. Resume from the original early filter for 20 generations on 28
   usable openings from 32 pairs beginning with seeds 6000/6001.
2. Run that original filter in eight live pairs starting at 6300/6301
   for 46 seconds each. Save 29 later pushes just before an incoming
   vibration, with a clear sensor history and at least one completed
   recovery. These are training examples.
3. Continue the first stage for 16 generations. Each generation draws
   three of 30 usable opening pushes from 32 pairs beginning at
   6200/6201 and three later pushes with replacement. Rescore generations
   4, 8, 12 and 16 on all 59 training examples and select the highest
   average. Neither stage selects on the one-minute evaluation.

Both stages start a new cross-entropy search with standard deviation
0.075, 12 mirrored candidate pairs, the current mean and five elites.
Classic supplies a separate reference. The original early and late
checkpoints are held fixed in the longer comparison. They have fewer
training generations. The single-reading test below isolates the role of
the warning with the controller fixed.

## Reading the longer test

Use 20 unseen matched starts from 6600/6601 through 6638/6639. Each
condition runs two interacting climbs for 60 seconds with no resets.
The first site starts further into the climb. All three conditions use
the same initial offsets. A matched pair of seeds is the independent
unit. Confidence intervals are percentiles of 20,000 paired resamples
using NumPy seed 42. They measure variation across starts for these
particular checkpoints.

- A landing below the upper hill means the attempt **never reached** the
  upper section before landing. This includes premature rollbacks. The
  separate `fall` trigger counts a settled fall during a push. A normal
  rollback from the top is part of the ordeal.
- Upper-hill visits count attempts that reached the upper section,
  including the opening attempt and unfinished pushes by the cutoff.
  Upper-hill time measures only the live minute, sampled every 0.1 s.
- Average stone position and final displacement are per climber. A
  rollback can move the stone far downhill after a successful push.
  The two distances answer different questions.
- For each eligible push we can branch just before a vibration. Keep
  the first such branch per attempt. Replay the recipient with the same
  measured forces and the same weights, suppressing one reading in the
  control. The weak force still arrives and the strong pulse is still
  sensed. Keep the recorded incoming tape fixed until the next landing
  or 20 seconds, whichever comes first. Beyond the live minute, only
  waves already in flight at the branch are included. Count unfinished
  pushes separately. This isolates a single decision history and removes
  subsequent reciprocal feedback. It does not estimate what would happen
  if warnings were disabled for both climbers throughout the minute.

## Results

Generation 12 of the mixed stage won the training comparison. The clearest
advantage in the live test was **fewer landings before the upper hill**.
The effect of the additional training is less certain. The previous
warning-aware filter already did well on these starts.

| Across 20 one-minute runs | Continued training | Original early | Reactive |
| --- | ---: | ---: | ---: |
| Landings before upper hill | 23 | 28 | 53 |
| On first attempts | 1 | 2 | 11 |
| On later attempts | 22 | 26 | 42 |
| In the final 30 seconds, all attempts | 10 | 16 | 24 |
| Settled fall triggers, any height | 22 | 29 | 48 |
| First landings, back / front | 37 / 3 | 37 / 3 | 31 / 9 |
| Later landings, back / front | 46 / 16 | 54 / 12 | 53 / 22 |
| Completed rises / all landings | 97 / 102 | 100 / 106 | 111 / 115 |
| Median completed rise | 3.08 s | 3.08 s | 3.08 s |
| Attempts reaching the upper hill | 83 | 84 | 69 |
| Mean seconds on upper hill per climber | 4.36 | 4.36 | 3.41 |
| Mean stone position | 0.98 m | 0.79 m | 0.37 m |
| Mean displacement at 60 seconds | −1.78 m | −2.53 m | −2.68 m |

All sites landed. No landings occurred during the private prelude and no
search failed. Some rises were still in progress at the cutoff. None of
the climbers reached the summit. The final displacement reflects the
staggered starts, with one stone already high up the slope at time zero.

Compared with reactive control, the new pair had fewer early landings on
15 starts, tied on two and had more on three. The mean reduction was 1.50
per pair (95% interval 0.60–2.50). After the first attempts the reduction
was 1.00 (0.15–2.05). In an exploratory split by landing time, the last
30 seconds alone showed 0.70 fewer (0.15–1.30). Pair 6632/6633 had nine
early landings under reactive control. Excluding that pair as a sensitivity
check leaves 22 versus 44 on the other 19 starts, with the full table
retaining all 20.

The new pair averaged 0.70 more attempts reaching the upper hill per
minute than the reactive pair (0.25–1.10). Final displacement improved by
0.90 m on average (−0.71 to +2.81 m), with only nine positive differences.
There is no clear advantage in final distance. Against the previous early
filter, the estimated reduction was 0.25 early landings per pair (−0.45
to +0.95), too uncertain to attribute a gain to continued training.

### Does the reading itself matter?

The new pair supplied 88 eligible snapshots from 87 attempts. At all
available 0.1 s samples the intact replays matched live stone position
exactly. Count only the first eligible snapshot per attempt. Pair 6624/6625
had no eligible opening because the receiver fell before the first warning.
That landing remains in the live results.

| First eligible warning | Reached upper hill | Landed early | Still open at 20 s |
| --- | ---: | ---: | ---: |
| Opening, intact | 19 | 0 | 0 |
| Opening, one reading hidden | 10 | 9 | 0 |
| Later, intact | 43 | 21 | 4 |
| Later, one reading hidden | 30 | 35 | 3 |

On later attempts, sensing the warning changed an early landing to
reaching the upper hill 19 times. Seven attempts went the other way.
Averaging within each pair first, the estimated change in early landing
rate was −24 percentage points (−38 to −10). These are conditional
results for the states visited by the new pair.

The film uses one illustrative third climb from 6602/6603, site 0. The
vibration arrives at 39.64 s and the main shock at 40.84 s. Only the
warning reading changes. The hidden branch lands on its front at 43.32 s.
The right panel holds that frame while the left continues to the upper
hill. The label marks the hold. The comparison ends before the next
normal rollback.

## Reproduce

First train both [original filters](echo.md#reproduce). Use fresh folders
for the new runs. The seed ranges, durations and default wave strengths
are set in the respective commands.

```sh
uv run --locked python -m sisyphus.lif.collect_echo runs/later runs/early-filter/weights.npz --workers 2
uv run --locked python -m sisyphus.lif.train_echo runs/first --endurance \
  --resume runs/early-filter/weights.npz --generations 20 --threads 4
uv run --locked python -m sisyphus.lif.train_echo runs/mixed --endurance \
  --resume runs/first/weights.npz --later runs/later --seed 6200 \
  --generations 16 --threads 5 --select-every 4
uv run --locked python -m sisyphus.lif.endurance runs/early-minute runs/early-filter/weights.npz
uv run --locked python -m sisyphus.lif.endurance runs/late-minute runs/late-filter/weights.npz --mask-small
uv run --locked python -m sisyphus.lif.endurance runs/new-minute runs/mixed/selected.npz --snapshots
uv run --locked python -m sisyphus.lif.compare_endurance \
  runs/new-minute runs/early-minute runs/late-minute > runs/minute-results.json
uv run --locked python -m sisyphus.lif.probe_endurance runs/new-minute runs/mixed/selected.npz \
  --summary runs/warning-results.json --record > runs/warning-trials.json
```
