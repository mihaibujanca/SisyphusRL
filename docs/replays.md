# Replays and reversal modes

## Reference replays

The [Heavy and Steep commands](../README.md#render-a-replay) both start
from seed 100. In Heavy, watch how much ground he can lose after getting
up. In Steep he lands face down and has to get his knees under him.
Planning takes time, but the film plays at simulation speed. Add
`--debug-roll` to mark the stone.

[Classic](../sisyphus/push.py) reads the body, stone and palm forces and
commands ten joint servos 50 times a second. As [grip](../sisyphus/reversals.py)
changes, [Cycle](../sisyphus/cycle.py) switches between pushing, sliding,
settling and getting up. At each landing the [planner](../sisyphus/handoff.py)
tries rises in copies of the scene and previews eight seconds of pushing.
The chosen rise runs without feedback, then Classic takes over.

To compare two endings to the same [pause](pause.md), run
`uv run replay.py pause resume`. To vary what brings him down, run
`uv run replay.py normal fatigue divine slip combined`. The [early
films](early-experiments.md) use a different controller.

## Four falls and recoveries

Use Python 3.12, uv and FFmpeg with libx264. Run from this checkout.

```sh
uv run replay.py sequence
uv run replay.py sequence --debug-roll
```

The first command renders a 76-second continuous take at 1280 × 720.
The second adds a rotation marker for debugging. All modes hide the marker
by default. It affects rendering only.

[Sequence](../sisyphus/sequence.py) starts with the loaded recovery below.
For each subsequent landing the planner adapts a different example from
[previous searches](../policies/rise_examples.npz). The example rows hold ten
normalized motor targets and thirteen guide pose coordinates. The planner
scores the poses in simulation and tests whether Classic can take over.
The four recoveries begin at about 12, 31, 47 and 66 seconds.

This is a selected demonstration. Push cadence varies between 99.9% and
100.2% of Classic. On the third rollback the controller blends in the
low-hand policy before switching back to Classic after the rise. These
choices favour forward falls. Falling flat on his back still defeats this
recovery. There are no position resets or cuts between attempts.

## Replay the recovery under load

```sh
uv run replay.py loaded
```

This 26-second take uses the same face-down landing as the seed 0 cycle
below. The stone presses against him while he gets up. Classic takes
over again at 17.44 s. Both the climb and the recovery play at real speed.

[LoadedRise](../sisyphus/loaded.py) uses a [previous successful search](../policies/rise_front_guide.npz)
as a guide. Its blocks are motor targets sampled at 50 Hz. The planner
tries smoother variations over longer intervals, rewards sustained pressure
on the hands and checks that Classic can resume pushing. Head contact can
also occur. This is a selected open-loop recovery for one landing. It has
yet to be tested as a repeatable skill across different falls.

The replay writes `loaded.mp4` and `loaded.npz` in a new directory under
`runs/replays/`.

## Replay the continuous cycle

```sh
uv run replay.py cycle
uv run replay.py cycle --seed 0 --seconds 22
```

The first command renders 44 seconds with two recoveries. The second varies
the initial arm angles and gives a face-down landing on the first descent.
Each run creates a new directory in `runs/replays/` containing `cycle.mp4`
and `cycle.npz` with 50 Hz physics states, the initial stone coordinate and
the controller phase. The original `combined` mode still plays one descent.

[Cycle](../sisyphus/cycle.py) keeps a single MuJoCo simulation running.
Near the bottom, body-ground grip increases as the pelvis travels through
a 90 cm band beginning at x = 0.4 m. This approximates a rough patch using
one friction value for the whole climber. His body catches the stone.
The stone retains its rolling contact and can keep moving as he rises.

Once the slide slows, the planner samples motor commands from the actual
landing. It screens possible handoffs in batches, then checks each promising
one in a private copy of the scene. Classic must stay up and advance the
stone over a metre in 3.5 seconds while following it uphill. The live body
executes the chosen recovery open loop, then Classic resumes feedback
control. Slip becomes possible again when the stone reaches x = 3 m.

The search takes wall time at each landing. It can find acrobatic rolls
or give up after four searches. A failed search raises an error and there
is no reset. These are candidate demonstrations for learning recovery
under load. The earlier get-up policy often gets pinned in this setting.

## Reversing the climb

### Saved modes

Run `uv run replay.py` from this checkout to regenerate **Normal** (A),
**Fatigue** (B) and **Divine** (D). Select any subset by name.

```sh
uv run replay.py divine
uv run replay.py normal fatigue
uv run replay.py slip combined
```

The [replay script](../replay.py) pins its Python dependencies and requires
FFmpeg with libx264 on the system path. It runs the Classic policy from the
original contact pose without training or randomization. Each invocation
creates a fresh folder under `runs/replays/` with a 25 fps MP4 and 50 Hz
NumPy trace for each mode. Use `--out PATH` to choose a new directory.
The same names work with `Attempt("divine")` and `simulate("divine")`
in `sisyphus.reversals`.

Keep Fatigue for the way the body visibly gives out. Divine puts the
cause of failure outside the climber. Both are useful even though they
do not deliver a shared descent. For that, use `slip` (G) or `combined` (H).

### Future idea · the mountain gives way

Revisit F as a catastrophe on a biblical scale. A fracture could race
down the slope until a whole section of the mountain breaks loose,
carrying both figures downhill. Keep the spare side view so the change
in the mountain's silhouette tells the story. The single sinking slab
remains a prototype. The off-centre weight in C was hard to see.

### Original eight experiments

[Reversal experiments](../sisyphus/reversals.py) run the saved Classic controller
continuously on the 9° incline with a 38 kg stone. The controller keeps trying
to push after it falls. No reset, recovery skill or bottom stop is active.

```sh
uv run python -m sisyphus.reversals runs/reversal_demo --trials 24
```

Choose a new output directory. Each 12.4 s attempt saves the starting boulder
coordinate and a 50 Hz trace of time, positions, velocities and any moving
terrain coordinates. Distances are projected onto the initial incline.

| Clip | What changes |
| --- | --- |
| A | Unmodified climb |
| B | Torque limits decline with positive actuator work, reaching a 6% floor under a 1,200 J budget |
| C | The centre of mass begins 4 cm downhill from the sphere centre and rotates with the stone |
| D | After 3.6 m an external force on the sphere ramps up to 190 N downhill, then fades out |
| E | Three 48 cm strips steepen the hill to 17.4° before a horizontal crest |
| F | A one-metre section sinks 32 cm when a foot advances past its trigger |
| G | Ground grip falls from 1.5 to 0.15 as the stone advances from 3 to 4.2 m |
| H | Same hill as E. After 8 cm of rollback, grip drops to 0.18 over the next 25 cm |

In G and H grip stays low for the rest of the attempt. The stone keeps
its own floor friction. The work budget, falling slab, external force and
traction changes are experimental rules. No scenario dictates a fall or
sets the speed of the boulder.

The optional trials vary the starting shoulders and elbows using matching
seeds. They allow 16 s for the stone to cross its starting coordinate
downhill. A joint return means the pelvis is also back at or below its
starting coordinate and still downhill of the stone at that instant.
It does not require continuous contact or a successful recovery.
