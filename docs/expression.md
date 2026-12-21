# Does the same character come through in two skills?

The [experiment](../sisyphus/expression.py) looks for two successful
takes that differ in how abruptly the body moves. Both start from the
same real landing, with a 50 kg stone at 9°. Each take runs continuously
from the opening push through the fall, recovery and return to the upper
hill. The search compares completed simulations offline.

```sh
uv run --locked python -m sisyphus.expression runs/expression --seeds 101 100 164 165
uv run replay.py --fall-trace runs/expression/101/restrained.npz
uv run replay.py --fall-trace runs/expression/101/frantic.npz
```

Use a new folder. Each seed has an opening trace, a landing snapshot and
a `comparison.json` report if it reached a landing. The report lists
failed searches, each attempted combination, and the two selected row
indices in order of increasing intensity. A landing with no eligible pair
produces no comparison movies.

## One measure, two skills

Average each of the ten joint velocities over 100 ms. Subtract the average
over the next 100 ms. Slide this comparison forward one control tick at
a time and take the root mean square across joints and time. The result
is in rad/s. A constant joint speed contributes zero. Reversals and bursts
of speed raise the score. It measures the motion that occurred, including
the effects of contact. The words *restrained* and *frantic* are hypotheses
about how a viewer might read a low or high score.

- **Rising.** Seven searches vary how far motor targets scatter, how long
  each sample lasts and how gradually it replaces the previous target.
  The same sampling rule applies to every joint. Each proposal must pass
  the existing eight-second Classic handoff preview.
- **Pushing.** Each successful rise gets seven push variants. One is
  Classic. The others scale its clock frequency, periodic input and
  feedback across all joints. These settings came from a preliminary
  sweep of 384 combinations on starts 100, 103 and 109. The underlying
  checkpoint and its learned coordination stay fixed.

Keep takes that reach x = 4.21 m within 45 seconds of handoff without a
new fall. Both palms must each exert more than 1 N uphill on at least 70%
of the control ticks over the last two metres. Compare pairs whose times
over that stretch differ by at most 10% of the shorter time. Choose the pair
that maximizes the smaller of the two intensity ratios, one for each skill.
A large change in pushing cannot compensate for an unchanged rise.

## Observations

| Start | Eligible takes / attempted | Rise intensity, low → high | Push intensity, low → high | Last 2 m, low → high |
| --- | ---: | ---: | ---: | ---: |
| 100 | 17 / 35 | 2.66 → 3.87 | 0.81 → 1.26 | 6.26 → 6.36 s |
| 101 | 16 / 49 | 2.93 → 5.77 | 0.61 → 1.26 | 6.34 → 6.58 s |
| 164 | 17 / 35 | 2.74 → 4.00 | 0.82 → 1.24 | 6.30 → 5.76 s |
| 165 | 18 / 49 | 4.35 → 6.85 | 0.62 → 1.24 | 6.24 → 5.74 s |

Two of seven searches on each of starts 100 and 164 found no plan, so
those starts each produced 35 combinations. All eight selected takes
used backward rolls. The times match only on the measured push segment.
On seed 101, for example, the calmer take lost more ground and took 46.80 s
from the opening to the upper hill, versus 40.54 s for the sharper one.

These are selected examples. A preview with Classic cannot guarantee success
with a different push controller. The next test is to fix a preference
before seeing the outcome, apply it on new landings, and measure how often
it changes both skills while preserving the climb. Keep the existing
[exploration probability](evaluation.md#style-and-exploration) independent
of that preference.
