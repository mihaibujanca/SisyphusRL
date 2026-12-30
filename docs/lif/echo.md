# Does moving before a shock help?

Two climbers share the same controller. One lands. The other feels a faint
vibration, shifts his feet and lowers his head before the stronger shock
reaches him. This experiment asks whether that movement helps him keep
pushing. The answer depends on how long we watch.

## The physical cue

In the original single-pulse world the landing transmits 12% of the downhill
stone momentum shed, after 0.30 s. On 28 eligible mid-climb starts out of
32, Classic gained 0.716 m in 2.5 s with that pulse and 0.799 m without it.
All 28 heads were above 1 m at the endpoint. The pulse sensor only registers
a load after arrival, so that single pulse gives no advance warning of itself.

This **optional change to the world** gives each actual landing two paths
to the other climb. A weak pulse (3%) arrives after 0.30 s and a strong one
(46%) after 1.50 s. Each lasts 20 ms, split 70% to pelvis and 30% to stone,
downhill. Coupling runs both ways. The fixed 1.20 s gap makes the shock
predictable. This demonstrates learning to use a local cue. It leaves open
whether the climber can anticipate an irregular fall from body or stone
motion alone.

Both sites use the same fixed Heavy Classic weights, 50 kg stone, 9° base
slope, Combined hill and hold planner. The five paired motor offsets now
have a limit of 0.16 normalized units for all learned arms, up from 0.045
in the earlier experiment. The original modes keep their defaults.

## What was learned

A separate causal filter stores each site's last 16 local pulse readings
at 10 Hz. Two saturating transforms of each reading, tanh(I/3) and tanh(I/18),
feed six interpolated lag coefficients per transform per action. The 60
coefficients are shared. Each site has private memory. Classic continues
to respond to body and stone state. The filter has no input for time to
impact, the other site or its queued pulses.

We fit one filter with all readings and a second with readings below 8 N·s
in magnitude masked. Masking leaves the physical vibration and Classic's
feedback intact. Each search used 42 generations, 20 mirrored candidate
pairs, the current mean, a Classic reference and seven elites. Each
generation scored six matched starts drawn from 28 usable training pairs
(seeds 6000/6001 through 6062/6063). A source prelude of 10.6–12.4 s and
a receiver prelude of 0–1 s put the receiver partway into a push.

The score was signed uphill stone travel over 4.1 s minus 0.65 m if a
point 0.55 m along the torso from the pelvis fell below 0.95 m. There was
no pose, timing or synchrony reward. Training used private batched previews
with fixed grip and no recovery planning. Evaluation ran both complete
live simulations, including planning, contact changes and subsequent falls.

## First shock on previously unseen starts

Of 32 pairs (6100/6101 through 6162/6163), 6156 landed in its private prelude.
All 31 eligible openings were back landings with successful searches. Each
comparison starts from a saved pair 0–80 ms before the weak pulse. We keep
all outcomes, including a receiver that rolled back. Positive displacement
means uphill. The table covers the next 4.1 seconds.

| Receiver control | Mean stone travel | Additional landings across both sites |
| --- | ---: | ---: |
| Uses early vibration | 1.168 m | 2 |
| Trained separately with small readings masked | 0.806 m | 1 |
| First filter with small readings masked at test | 0.613 m | 1 |
| Classic alone | −0.066 m | 1 |

No searches failed in these four arms. The early filter beat the separately
trained filter on **29 of 31** starts. The paired mean gain was **0.363 m**
(95% bootstrap interval 0.232–0.509 m). Intervals resample matched starts
20,000 times with NumPy seed 42. They describe start variation for these
weights and omit variation across training runs.

Before the strong pulse, the median peak difference between the same
filter with and without the early reading was 10.0 cm for the more displaced
foot and 8.2° for the shoulder. The median peak head drop was 2.9 cm.
Distances compare geometry centres in slope coordinates, including translation.
The illustrative film uses 6118/6119, chosen for a clear pose. The source
lands at 3.76 s. The receiver feels 3.04 N·s at 4.06 s and 46.59 N·s at 5.26 s.

Three checks separate possible explanations.

- **Omit the strong pulse.** Poses match the delivered trials up to its
  scheduled arrival. Access to the early reading adds 0.142 m on omission
  trials versus 0.556 m on delivered trials. The difference is 0.414 m
  (95% interval 0.221–0.647 m). Some of the gain generalizes to ordinary pushing.
- **Clear the receiver's filter memory** at the last decision before the
  strong pulse, leaving its physical state intact. It retains a 0.427 m
  gain over the same masked filter (95% interval 0.260–0.620 m). Pre-impact
  motion matters. The test includes velocity, contact and stone position.
- **Advance the strong pulse by 0.60 s.** The early filter gains 0.872 m
  versus 0.687 m masked. The benefit shrinks when there is less time to move.

## Forty seconds of reciprocal coupling

Eight additional pairs (6300/6301 through 6314/6315) ran for 40 s each.
The pair is the unit of comparison. The first column uses the early filter
and the second uses the separately trained masked filter.

| Metric | Early | Late |
| --- | ---: | ---: |
| Mean net stone travel per site | −2.15 m | −2.92 m |
| First landings, back / front | 9 / 7 | 15 / 1 |
| Later landings | 20 | 15 |
| Completed handoffs / landings by cutoff | 35 / 36 | 29 / 31 |
| Median completed rise | 2.80 s | 3.08 s |
| Crossings into upper section | 17 | 15 |

All sites landed and there were no failed searches. Only four of eight pairs
gained more ground with the early filter. The mean paired difference of
+0.77 m has a 95% interval of −1.38 to +2.92 m. Both groups lost ground on
average. The short-term benefit has yet to translate into a reliable
advantage across repeated falls.

## Reproduce

From the repository root with Python 3.12, use fresh output directories.
The film requires FFmpeg with libx264.

```sh
uv sync --locked
uv run --locked python -m sisyphus.lif.train_echo runs/early-filter
uv run --locked python -m sisyphus.lif.train_echo runs/late-filter --mask-small
uv run --locked python -m sisyphus.lif.evaluate_echo runs/matched \
  runs/early-filter/weights.npz runs/late-filter/weights.npz
uv run --locked python -m sisyphus.lif.echo runs/early-pair \
  runs/early-filter/weights.npz --seed 6118 --seconds 32 --film
uv run --locked python -m sisyphus.lif.echo runs/late-pair \
  runs/late-filter/weights.npz --seed 6118 --seconds 32 --mask-small
```

The evaluator saves signed distances, skip reasons, event logs, receiver
poses and paired estimates. For longer trials use the last two commands
with fresh destinations, 40 seconds and each even seed from 6300 to 6314.
The single-pair runner accepts `--classic`, `--omit` and `--mask-small`.
Supply the mask explicitly even for the late checkpoint. This lets you
test either filter with either sensory condition.
