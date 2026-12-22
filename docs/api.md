# Sisyphus motor API

One Motor owns one continuous climb, including falls and recoveries.
Calls advance simulated time. Between calls the world stays still.

## Try it in the playground

Double-click Playground.command on macOS, or run this in the checkout.

```sh
uv run --locked python playground.py
```

Edit the Python on the right. Press ⌘ Return or Ctrl Return to run the
selection, or the whole editor when nothing is selected. Try this first.

```python
reset(seed=180)
motor.push(4)
motor.pause()
motor.resume()
motor.push(5)
```

Change 4 to 6.08, then 6.00. At 6.00 he falls during the pause and
resume() raises ValueError. The movement up to the error is still there.
Use the menu above the editor for examples that check each decision.

- Each run finishes simulating before playback starts. Select a line
  and run it again to continue from the current motor state.
- Drag the timeline to inspect a pose. End shows the live state.
  The speed menu affects playback only. Scrubbing never branches the
  simulation. The buttons under the view act on the live state.
- Variables and functions persist until you close the window. Selecting
  an example replaces the editor text. Undo recovers your previous edit.
- Top-level expressions display a summary. Use print(result) for every
  field. The last displayed value is available as _. Use print inside
  loops and functions. Output appears when the run finishes.
- Code runs as ordinary local Python with your account's permissions.
  Run trusted code and keep loops bounded. The editor has no autosave.

### Playground names

```python
reset(seed=180, *, mass=50, slope=9, gait="classic",
      search_seed=0, preference=None)
restart()
```

reset creates a new motor, using defaults for omitted arguments. It
replaces playback history. restart() and Reset scene reuse the most
recent starting settings. Both return None. Other variables persist.
The viewer follows the motor created by reset. Use a different name for
any separate Motor you construct.

The workspace provides motor, reset, restart, GAITS, Preference and
NumPy as np. The scene keeps a trace in RAM until reset. Nothing is
written to disk automatically. A script with several resets displays
only the final scene.

## Use from a script

```python
from mujoco.rollout import Rollout
from sisyphus.motor import Motor, GAITS, State, Result
from sisyphus.choice import Preference

with Rollout(nthread=4) as pool:
    motor = Motor(pool, 4, seed=300)
    first = motor.push()
    if first.outcome == "landed":
        rise = motor.recover("braced")
        if rise.outcome == "handoff":
            attempt = motor.push()
            print(attempt.outcome, attempt.steep_s, attempt.peak_x)
```

### Motor constructor

```python
Motor(pool, threads, *, seed, mass=50, slope=9, gait="classic",
      search_seed=0, preference=None, record=False)
```

- pool and threads. A live MuJoCo Rollout and its worker count.
  Keep the pool open for all calls. A pool can serve successive trials.
- seed. Nonnegative integer varying the opening arm pose.
- mass and slope. Stone mass in kg and base incline in degrees.
  Heavy uses 50 and 9. Steep uses 38 and 11. Both use the Combined hill.
- gait. Opening controller. GAITS contains "classic", "braced", "stoic",
  "low" and "thigh". Gait affects pace, posture and the next fall.
- search_seed. Random seed for proposing ways to get up.
- preference. None takes the first passing rise. To compare alternatives
  use Preference("direct", explore=0.3, attempts=3, seed=0). Styles are
  "direct", "roll", "quick" and "compact". attempts counts extra searches.
  explore is the probability of choosing a different verified plan when
  available. Its seed controls selection independently of search_seed.
- record. True retains the 50 Hz live trajectory in memory. Defaults to
  False in scripts. The playground enables it for playback.

## Methods

### motor.observe() → State

Read the live state without advancing time. Check available before
acting. Availability means the action can be attempted. Invalid actions,
unknown gaits and invalid durations raise ValueError before movement.

```python
s = motor.observe()
print(s.available, s.gait, s.stone_x)
```

### motor.push(seconds=None) → Result

Keep the current gait through a climb and any descent. Supply a positive
multiple of 0.02 seconds for a short segment. Repeated calls preserve
the gait clock. Omit seconds to run up to 60 simulated seconds.

- elapsed. Completed the requested duration.
- landed. The body reached the recovery decision before planning.
  The stone may still be moving. Choose recover(gait).
- summit. The stone reached x = 6 m. The take ends.
- timeout. The default 60 seconds expired. Inspect available to continue.

At a time boundary the next push may report a landing with zero elapsed
time. Crossing the steeper section at x = 4.21 m does not end a push.

### motor.recover(gait) → Result

Available at a landing. Pick the next gait before planning. The search
previews it on copies of the world. The live rise runs open loop.

- handoff. The rise finished and the requested gait is active. Call
  push() to find out whether he can sustain the climb.
- no_plan. No verified rise. The live pose and gait are unchanged.
  A retry samples new plans and takes wall time. Bound your retries.

### motor.pause() → Result

Run the five-second balance controller during a Heavy Classic climb
below the steeper section. Entry timing matters. The benchmark covers
the opening climb. This is a fixed balance skill without fatigue recovery.

- paused. He survived the pause. The next available call is resume().
- fell_during_pause. The take ends after the five-second window.

### motor.resume() → Result

Try learned transfers from the end of the pause. Selection uses private
lookahead through the upper slope. Only the transfer executes live.

- handoff. Classic is ready for its first tick. Call push() to proceed.
- no_plan or failed_transition. The take ends. Check after.available
  to distinguish this from a failed rise that allows a retry.

### motor.trace() → dict

Requires record=True and at least one tick. Otherwise raises ValueError.
Returns frames, phase, start, mass, slope and seed. Each row of frames
contains time, 16 positions and 16 velocities. phase names the movement
at each tick. The opening pose and private previews are excluded.
The trace is for rendering. It cannot restore planner or contact state.

```python
import numpy as np
from pathlib import Path

Path("runs").mkdir(exist_ok=True)
with open("runs/take.npz", "xb") as file:
    np.savez_compressed(file, **motor.trace())
```

Render from the terminal with uv run replay.py --fall-trace runs/take.npz.

## State fields

Each observation is an immutable snapshot. The x axis points uphill.

- time_s. Simulated seconds since the opening.
- phase. Current phase or terminal reason. An empty available tuple
  indicates that the take has ended.
- available. Tuple of valid method names, for example ("push", "pause").
- gait and gait_s. Selected pushing controller and its elapsed clock
  in seconds. The clock stops during balance and resets at handoff.
- trigger. "rollback", "fall" or None.
- head_m and pitch_rad. Head height above the slope plane in metres
  and unwrapped torso pitch in radians. Turns accumulate across rolls.
- body_x and body_vx. Pelvis position in m and velocity in m/s.
- stone_x and stone_vx. Stone centre position in m and velocity in m/s.
- palm_n. Instantaneous uphill force in newtons, left then right.

## Result fields

- action and outcome. Requested method and what happened.
- before and after. Immutable State snapshots bracketing the call.
- seconds and progress_m. Computed properties for simulated duration
  and signed change in stone x. A climb followed by a rollback may have
  almost zero net progress. Read the peak separately.
- planning_s. Wall seconds spent searching, excluded from simulated time.
- requested_gait. Requested recovery gait. Check after.gait for the
  actual controller. None outside recovery.
- motion. Selected "direct" or "roll" when a recovery preference was
  used and a plan was found. Otherwise None.
- transition. Chosen restart family, "long" or "short", when applicable.
- peak_x. Highest stone x in this push including the starting position.
- steep_s. Seconds from this push's start to the first uphill crossing
  of 4.21 m. None if there was no crossing from below. Both push metrics
  are None on other calls.

For design decisions and measured reliability see docs/motor.md,
docs/motor-inventory.md and docs/pause.md.
