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
uv run --locked python -m sisyphus.lif.population runs/off16 runs/mixed/selected.npz --gain 0
uv run --locked python -m sisyphus.lif.population runs/shared16 runs/mixed/selected.npz --gain 0.06666666666666667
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
records a null value. A failed search stops that site and leaves it visible
at the landing in the film. Count the failure.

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
