# Coupled Sisyphi

Can someone watching two climbs tell when one climber has learned to expect
the other's falls? The decisive comparison is what he does **before** a
disturbance, including occasions when nothing happens.

See [Preparing for a second wave](echo.md) for the two-climber training run,
matched controls and longer climbs. [Training across recoveries](endurance.md)
extends the test to a minute and separates early falls from upper-hill rollbacks.

[Sixteen climbs](population.md) connects all sites and shows how to reduce
the number of neighbours one distance at a time.

## Technical assessment

Classic is a local linear feedback controller with a gait clock. Its NPZ
weights already close the loop at 50 Hz. The separate balance and recovery
experiments have different actions and training objectives. None supplies
a memory that follows Classic through the descent and into the next climb.
Keep Classic, the Combined hill and the unrestricted hold planner. Add a
small controller outside [Motor](../../sisyphus/motor.py) and a delayed
network outside the scenes. The original Heavy and Steep commands are
unchanged.

The continuous recovery call used to run a whole rise before returning.
`Motor.begin_recovery("classic")` now also offers planning alone. Follow
with `tick()` for each live interval. A tick yielding `landed` consumes
zero simulated time. Search runs in private copies without knowledge of
future pulses. Incoming forces can spoil a verified rise. The world records
a separately timed handoff and measures progress on the next attempt.

## First look

Use Python 3.12 from the repository root. Choose a fresh directory per run.

```sh
uv sync --locked
uv run --locked python -m sisyphus.lif.reference runs/ring --sweep
uv run --locked python -m sisyphus.lif run runs/pair --seconds 48 --film
uv run --locked python -m sisyphus.lif run runs/off --seconds 48 --strength 0
uv run --locked python -m sisyphus.lif run runs/tape --seconds 48 --restore runs/pair/start.json --replay runs/pair/events.json
cmp runs/pair/decisions.json runs/tape/decisions.json
```

Open `population.mp4` for the silent matched side views. Film requires
FFmpeg with libx264 and a common slope. The camera follows each body.
`population.png` is the separate scientific view. Read raster marks as
settled landings, arrivals and omissions. The lower panel is blank where
there are too few complete cycles to measure phase.

### Abstract reference

[simulate](../../sisyphus/lif/abstract.py) needs only NumPy. A constant
drive is solved from the requested free period minus the refractory time.
The leak uses the exact exponential step. Add Gaussian noise scaled by the
square root of the step, sum delayed jumps, then test all thresholds
simultaneously. Reset immediately and discard inputs during refractory
ticks. Spike times are quantised. Delays round to ticks, minimum one.
The Python API also accepts vectors of frequencies and initial voltages.

```sh
uv run --locked python -m sisyphus.lif.reference runs/grid --n 24 --topology grid --columns 6 --frequency .5 --spread .05 --tau 2 --threshold 1 --reset 0 --delay .12 --strength .15 --refractory .4 --noise .005 --dt .01 --seconds 60
```

Both simulators support pair, chain, ring, grid and complete graphs. Grids have open
boundaries with row-major indexing. Weights apply per edge. A central
grid site can receive four pulses at once.

On the 16-site ring with seed 100, the 20-condition sweep gave these
60-second means, including transients.

| Strength | Delay (s) | Global order | Neighbour cosine |
| ---: | ---: | ---: | ---: |
| 0 | 0.02 | 0.114 | −0.092 |
| 0.15 | 0.12 | 0.220 | 0.796 |
| 0.35 | 0.02 | 0.957 | 0.975 |
| 0.35 | 0.46 | 0.002 | −0.987 |

The last row shows alternating neighbours. Look at the raster and signed
lags to distinguish spatial patterns with low global order. These units
are specific to the abstract model. There is no direct conversion from
a voltage jump to an impulse in N s.

### Physical model and controls

Each site has its own MuJoCo model, integration state, contacts, search
and random streams. Classic runs independently for a seeded prelude of up
to eight seconds. Recurrent agents observe their own prelude. Use
`--stagger 0` for a controlled common start. Site seeds are consecutive
from `--seed`. The Heavy defaults are 50 kg at 9 degrees.

A stone usually rolls into the body. At the existing landing trigger we
measure the drop in downhill momentum from the fastest downhill motion
since the last handoff to the current speed, clipping uphill velocity to
zero. This is a proxy for momentum absorbed over the descent. We have no
elastic substrate or direct measurement of energy radiated through rock.
Each neighbour receives that impulse times the edge weight after a delay.
The default 0.12 fraction acts for one 20 ms tick, 70% on the pelvis and
30% on the stone along the downhill axis. No body state is overwritten.
Stance and contacts determine the response. A settled landing emits at
most once, including on failed search. A handoff re-arms the measurement.
There is no forced fall, artificial immunity or hidden instability timer.

In the 48-second Classic control above, seed 101 settled at local time
15.40 s. Its 108.62 N s momentum loss delivered 13.03 N s to seed 100
at population time 8.30 s. Seed 100's opening landing changed from back
at local 15.56 s to front at 17.40 s. Both conditions had two opening
and two later landings, with zero failed searches. Both later coupled
attempts peaked below the upper section. These are two starts and a
single reciprocal history. Avoid treating repeated falls as independent
samples. Tape and live decision logs matched for the original trajectory.
To test reciprocity, perturb the source on both branches. Tape still
delivers recorded arrivals, even after source removal.

## Training and comparison

```sh
uv run --locked python -m sisyphus.lif run runs/solo --n 1 --stagger 0 --seconds 44
uv run --locked python -m sisyphus.lif train runs/periodic --n 1 --source periodic --period 3 --omit .25 --mode predictive --seconds 24 --updates 2
uv run --locked python -m sisyphus.lif train runs/shared --checkpoint runs/periodic/policy.pt --seconds 32
uv run --locked python -m sisyphus.lif run runs/frozen --checkpoint runs/shared/policy.pt --seconds 65
uv run --locked python -m sisyphus.lif run runs/ablated --checkpoint runs/shared/policy.pt --seconds 65 --ablate
```

These are CPU smoke runs. The short updates check gradients, checkpoint
transfer and execution. They do not establish that the predictions are
useful. For longer trials try `--seconds 90 --chunk 900` and multiple
updates. Compare held-out seeds using identical flags and Classic weights.
Use `--mode reactive`, `recurrent` and `predictive` on separate training
runs. Omit the checkpoint for frozen Classic. Compare `--source random`
(exponential intervals), `periodic` (random starting phase), `noisy`
(relative interval SD set by `--jitter`) and `quasi` (incommensurate
interval modulation). Use `--amplitude` in N s. Omissions preserve the
source schedule. For a purely endogenous population leave out `--source`.

* Inputs are 35 scaled local features from Classic, stone position and the
  previous decision's integrated disturbance. No time, ID, neighbours,
  planner results or future arrivals enter the actor or critic. Decisions
  precede delivery. Simultaneous shocks add. The local gait clock remains
  private to Classic.
* The policy chooses five bounded, left-right symmetric offsets for hips,
  knees, ankles, shoulders and elbows at 10 Hz. Each adds up to 0.045 to
  the normalised Classic target during pushing. The mean starts at zero.
  Memory keeps updating during descent and recovery. No explicit brace,
  waiting or social action is supplied.
* Reward is signed uphill displacement minus 0.01 per decision, plus 6
  on summit or minus 6 on failed planning. A stationary decision costs
  time, downhill motion loses progress, and there is no payment for
  resetting, predicting or synchronising. Inspect low progress, waiting,
  escaped stones, missed triggers and early falls for exploitative or
  ineffective behaviour. Lost progress can still favour conservative play.
* PPO uses a private value estimate, fixed Gaussian exploration before
  tanh, three passes and clipped ratios. Shared parameters receive
  gradients from separate histories. The GRU keeps state across falls,
  handoffs and updates. Gradients stop at chunk boundaries (default 512
  decisions) and rollout boundaries. GAE uses gamma 0.997 and lambda
  0.99. Value bootstrap continues at truncation. No automatic respawns
  occur. Failed planning and summit end that site's history. Training
  stops early when no sites remain active. Loading a checkpoint starts a
  fresh optimiser and environment for the next stage.
* Only predictive training adds binary cross entropy for arrivals within
  0.5, 2 and 6 seconds, weighted by `--aux`. The last incomplete windows
  are masked per horizon. The forecast comes from the same recurrent
  representation. Its labels are built after collection. Forecasts are
  never fed back as observations. The matched recurrent control omits the
  head. `--ablate` clears state before every inference.

## Interventions and counterfactuals

```sh
uv run --locked python -m sisyphus.lif run runs/removed --checkpoint runs/shared/policy.pt --schedule docs/lif/removal.json --seconds 65
uv run --locked python -m sisyphus.lif run runs/continued --checkpoint runs/shared/policy.pt --restore runs/removed/at-2000.json --seconds 25
uv run --locked python -m sisyphus.lif run runs/pulse --checkpoint runs/shared/policy.pt --schedule docs/lif/pulse.json --seconds 65
```

The example schedules save at 40 seconds just before the change. Choose
a later time if rhythms have yet to settle. Frozen inference uses the
mean action. Reuse the same checkpoint and thread count when restoring.
World JSON contains physical integration state, partial plans and search
RNG, private memory, source RNG, graph and in-flight impulses. It excludes
policy weights, previous logs and future schedule commands. Schedules
use relative seconds in 0.1 s increments. Events and tapes use absolute
50 Hz ticks. Commands at the same time run in file order.

With the short training commands above and seed 100, site 0 received no
new pulse between 40 and 65 seconds even in the continued pair. All 250
of its decision records matched after removal. This is a useful check for
information leakage. It tells us little about an omitted expected event.
The 12 N s pulse at 40 seconds left the action chosen at that instant
unchanged and shifted the next arrival at site 1 from 58.98 to 61.32 s.
That is a timing change in one trajectory. The forecasts in this short
run stayed near 0.5.

Use [World.intervene](../../sisyphus/lif/world.py) between decisions in
Python, or supply a JSON array with `at`, `kind`, site `i` and the fields
below. The observer can inspect every site while the agents cannot.

| Kind | Additional fields and effect |
| --- | --- |
| save | No site needed. Writes a branch point in the run folder. |
| remove / add | Delete a site or insert an isolated one with `seed` and optional `mass`, `slope`, `warmup` ticks. |
| replace | Fresh body and empty memory with `seed`, same links and shared weights. |
| forget | Clear only this site's recurrent state. |
| freeze | `enabled` holds body and memory fixed. Pulses during the hold are discarded. |
| silence | `enabled` suppresses new emissions. |
| disconnect / connect | Directed `target`. Connect sets or updates `strength` and `delay` in seconds. Repeat for reverse direction. |
| capacity | `scale` multiplies the original actuator force limits. |
| shock | Inject `amplitude` N s once. |
| source | Start or replace a local generator with `mode`, `period`, `amplitude`, `omit`, `jitter`. No additional fields turns it off. |

Changing edges or removing a source leaves previously emitted waves in
flight. Removing the recipient cancels its pending deliveries. Replaying
a tape clears live sources and in-flight queues and blocks new reciprocal
transmission. Keep the same recipient indices. A replacement has the
same pretrained skill and starts with empty experience. Independently
trained individuals and mixed online learning remain future experiments.

## Reading the evidence

* `events.json` contains exact arrival times, origins, omissions,
  interventions, landing side, trigger, time to peak, time to landing,
  upper-section crossing, search outcome and handoff duration. Local
  attempt times include the prelude. Planner seconds are wall time.
  `decisions.json` records pre-step posture, motor controls, local actions,
  forecasts and the subsequent outcome. `summary.json` separates opening
  and later falls, no-plan outcomes and censored histories. A handoff
  alone does not demonstrate a successful return.
* `population.npz` contains the raster and interpolated phases between
  consecutive events only. Global order and adjacent cosine require
  complete coverage. Edge phase-locking values and signed lags use
  pairwise overlap. `clusters` labels connected neighbours within 45°
  by the lowest column, with −1 for unknown phase. Cascades group
  adjacent events within `--window` seconds, reporting size, distinct
  sites and maximum graph distance from the first site divided by
  duration. These are descriptive coincidences, especially for extended
  chains of events. Use the actual emission log for causality. Spatial
  measurements reference the initial undirected graph. For changing
  membership or links, analyse stable epochs from separate snapshots.
* `behaviour-I.png` plots forecasts or action norms over time and the
  ten decisions strictly before real, omitted or circularly shifted event
  bins. Counts and Brier scores are in the summary. Compare the remaining
  agent with continued, replay and memory-ablated branches. Inspect the
  time course after the last in-flight arrival. Require held-out
  improvements in both anticipation and uphill performance before
  attributing a visible movement to learned prediction.
