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

## Can you still tell them apart when the landing changes?

The first comparison was hard to read. Both takes shared a descent and a
backward roll, and the speed filter excluded an obvious visible difference.

The [stride experiment](../sisyphus/response.py) crosses two existing
push policies with a continuous response to losing ground. The names
Classic and Stoic identify checkpoints. Watch without assigning either
one a character in advance.

```sh
uv run --locked python -m sisyphus.response runs/stride --seeds 136 176 177 178 179
uv run replay.py --fall-trace runs/stride/classic_0.0/136.npz
uv run replay.py --fall-trace runs/stride/stoic_10.0/136.npz
```

Each policy has a learned periodic input. With downhill stone speed
`v` in m/s, multiply that input by `1 + gain * clip(v, 0, 1)^2`.
The default comparison uses gains 0 and 10. Try intermediate values with
`--gains 0 2.5 5 10`. The usual joint limits still apply. The rule has no
phase input. It applies whenever the push controller acts, including
during the descent and in the recovery planner's handoff previews.
The rise itself still uses unrestricted search. Its movement can change
through the landing and the preview. It has no style objective.

Each run starts on the same 9° hill with 50 kg. Start 136 was selected
after looking at exploratory runs. The other four starts test those
same settings. All four combinations returned to the upper hill on 136.

| Controller | Gain | Returned on starts 176–179 | Miss |
| --- | ---: | ---: | --- |
| Classic | 0 | 3/4 | Fell again on 178 |
| Classic | 10 | 4/4 | |
| Stoic | 0 | 4/4 | |
| Stoic | 10 | 3/4 | Lost the stone on 179, timed out before recovery |

Both Classic variants fell early on 179. Their returns count from that
first fall. On 136 Classic at zero gain came up from his knees while
Stoic at high gain rolled over his head. On 176 the roles reversed.
The gait contrast survived the change in start. The recovery contrast
depended strongly on the landing. These are exploratory runs.

Each folder has a `results.jsonl` with the controller, gain and outcome.
For a saved landing, call `configure(cycle, gait, gain)` again before
restoring it. The snapshot itself only records simulator and trial state.
