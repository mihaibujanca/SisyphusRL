# Sixteen climbs

Can one landing gather a group into the same rhythm? The
[two-wave experiment](echo.md) gave one climber a warning before a
stronger disturbance. Here every landing reaches fifteen other climbers.
The controller sees the sum of local impulses over each 100 ms interval.
It gets no source labels or warning queue. A main shock from one neighbour
can arrive in the same interval as a warning from another.

## Run the population

Train the [two-site filter through the mixed stage](endurance.md#reproduce)
once. Use its selected weights unchanged for all runs. The runner uses
the Heavy body, Classic, the hold planner, a 50 kg stone and 9° base slope.
Each body has private memory. A seeded independent prelude of up to
12 seconds puts the sites at different points in their climbs. The same
seeds reproduce the same starting states across conditions. No learning
occurs during evaluation.

```sh
uv sync --locked
uv run --locked python -m sisyphus.lif.population runs/off16 runs/mixed/selected.npz --gain 0 --record
uv run --locked python -m sisyphus.lif.population runs/shared16 runs/mixed/selected.npz --gain 0.06666666666666667 --record
uv run --locked python -m sisyphus.lif.population runs/full16 runs/mixed/selected.npz --record --film
uv run --locked python -m sisyphus.lif.compare_population runs/group-comparison \
  runs/off16 runs/shared16 runs/full16 --labels "Uncoupled" "Shared impulse" "Full impulse per link"
```

These runs use 16 sites, a complete graph, seed 7000 and 72 simulated
seconds. Output destinations must be fresh. The runner saves start and
end states, event and decision logs, a landing raster, cycle statistics
and local behaviour plots. `--film` produces a silent 4 × 4 view in
row-major order. Grid position on screen has no effect on connectivity.
`--record` saves 50 Hz joint positions in `poses.npz`. The two options
are independent.

- **Uncoupled** retains the graph for measurement but transmits nothing.
- **Shared impulse** divides each landing's two pulses equally among
  the other 15 sites. This preserves the total transmitted impulse per
  landing from the pair experiment. Each local reading is much smaller.
- **Full impulse per link** sends the original 3% at 0.30 s and 46% at
  1.50 s to each neighbour. This multiplies the total transmitted impulse
  by 15. It is an experimental coupling rule, without a conservation law
  for energy transmitted between the separate simulations.

The comparison command checks starting states and durations. Each mark
is a settled landing. Early landings happened before that attempt reached
the upper hill. The busiest one-second window counts distinct sites. A
short burst of events can occur without lasting synchronization. Global
order is the magnitude of the mean unit phase vector, with phase advancing
linearly between actual landings. Compare only ticks bracketed by observed
landings at every site in every condition. If none qualify, the comparison
records a null value and plots the number of distinct sites landing in
the preceding second. A failed search stops that site and leaves it visible
at the landing in the film. Count the failure.

With `--record`, grey spans on the raster show when the stone centre is
more than 5 m downhill of the pelvis. This is a spectator measurement
only. A loose stone can keep rolling downhill on the infinite plane.
The settled-fall trigger requires a slow stone, so a body left behind can
remain in the push phase on the ground. Such a site can stop generating
landing events without any failed search. Final stone displacement in
that situation measures the runaway stone as well as the climb.

## First physical comparison

One set of sixteen matched starts ran for 72 seconds under each condition.
The entire group is one trial. Every site had a landing during the
72-second observation. Site 8 had already landed once during its
private prelude, so the first-attempt counts have denominator 15. The
warmup landing is excluded. No search failed during the prelude.

| Observation | Uncoupled | Shared impulse | Full per link |
| --- | ---: | ---: | ---: |
| Settled landings | 42 | 209 | 123 |
| Before reaching the upper hill | 1 | 194 | 112 |
| First landings, back / front | 13 / 2 | 12 / 3 | 7 / 8 |
| Later landings, back / front / other | 26 / 1 / 0 | 94 / 99 / 1 | 48 / 60 / 0 |
| First attempts landing early | 0 | 0 | 4 |
| Later attempts landing early | 1 | 194 | 108 |
| Completed handoffs | 38 | 200 | 119 |
| Median completed rise (s) | 2.87 | 2.52 | 2.80 |
| Failed searches | 0 | 0 | 1 |
| Distinct sites landing in busiest second | 3 | 9 | 10 |
| Stones over 5 m downhill of pelvis at end | 0 | 0 | 9 |

**Full per link.** Ten sites landed from 10.08 to 10.72 s. Site 15 failed
its recovery search at 23.06 s. Four sites had only one live landing, so
global order across all 16 is undefined. Nine stones escaped downhill.
Some of the apparently quiet intervals reflect a breakdown of the
climb-and-recover cycle. Do not rank the controllers by final distance.

**Shared impulse.** No stone opened a 5 m downhill gap. Every one of
the 194 later landings occurred short of the upper hill. The median of
the 16 individual median inter-landing times shortened from 29.64 s
uncoupled to 4.43 s. Frequent landings did not yield sustained alignment.
Comparing just the shared and uncoupled runs over their 10.86 s of common
phase coverage gave mean global order 0.165 and 0.526 respectively.
The overlap is short relative to the uncoupled cycle.

**Overlapping inputs.** At full strength 97 of 113 nonzero emissions
with both arrivals inside the run were followed by another nonzero
emission strictly within 1.20 s. With shared impulse it was 181 of 188.
A receiver gets only the sum of the local shake. The two-climber training
setup rarely asked it to handle such overlapping signals. These runs
cannot separate the physical effect of many disturbances from the effect
of the learned response. Keep the same graph and test the warning mask
before drawing conclusions about why the group fails.

## Thin the graph one distance at a time

Place sites 0 to 15 around a ring. `--topology ring --radius 8` gives
the complete graph. Reducing the radius through 7, 6, 5, 4, 3, 2 and 1
gives 14, 12, 10, 8, 6, 4 and 2 neighbours. The diametrically opposite
site appears only once. To hold the total transmitted impulse per landing
fixed, set `--gain` to the reciprocal of the degree. To hold every individual
pulse fixed, use `--gain 1`. Record which question a comparison addresses.

```sh
uv run --locked python -m sisyphus.lif.population runs/four-neighbours runs/mixed/selected.npz \
  --topology ring --radius 2 --gain 0.25
uv run --locked python -m sisyphus.lif.reference runs/abstract-four \
  --n 16 --topology ring --radius 2 --strength 0.075 --seed 7000 --seconds 72
```

The abstract leaky integrate-and-fire model shares the graph and timing
analysis. It has separate parameters for voltage jumps, leak and refractory
time. Its voltage jump has no direct conversion to physical impulse.

## Abstract timing check

With 16 abstract units on the complete graph, seed 7000 and 72 s, mean
global order was 0.194 with the coupling switched off and 0.999 with a
jump of 0.15 per edge. The default abstract delay is 0.06 s. These
statistics include the initial transient. They verify that the measurement
can detect a synchronized reference.

For a separate topology sweep, use the same 10 seeds (7000–7009) at
each radius. Discard the first 12 s and take the mean of each run's
global order. A fixed per-edge jump changes total input as edges are
removed. A fixed total jump changes individual pulse size.

| Radius | Neighbours | 0.15 per edge | 0.30 total |
| ---: | ---: | ---: | ---: |
| 8 | 15 | 0.999 | 0.991 |
| 7 | 14 | 0.998 | 0.990 |
| 6 | 12 | 0.996 | 0.985 |
| 5 | 10 | 0.995 | 0.987 |
| 4 | 8 | 0.994 | 0.976 |
| 3 | 6 | 0.988 | 0.956 |
| 2 | 4 | 0.877 | 0.933 |
| 1 | 2 | 0.828 | 0.828 |

At radius 1, nearest-neighbour cosine still averaged 0.941. Nearby
units can be close in phase while timing differs around the ring. This
alone cannot distinguish a wave from several groups.

```python
import numpy as np
from sisyphus.lif.abstract import Parameters, simulate
from sisyphus.lif.analysis import phases

for radius in range(8, 0, -1):
    for jump in (0.15, 0.30 / min(2 * radius, 15)):
        results = []
        for seed in range(7000, 7010):
            p = Parameters(n=16, seed=seed, seconds=72, topology="ring",
                           radius=radius, strength=jump)
            trial = simulate(p)
            theta, _ = phases(trial["time"], trial["spikes"])
            z = np.exp(1j * theta[trial["time"] >= 12])
            neighbour = (z * np.roll(z.conj(), 1, axis=1)).real
            results.append([np.nanmean(abs(z.mean(axis=1))), np.nanmean(neighbour)])
        print(radius, jump, np.mean(results, axis=0))
```
