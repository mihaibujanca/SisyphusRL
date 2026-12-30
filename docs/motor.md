# The boundary between movement and choice

Use the [API reference and playground](api.md) for signatures, commands
and examples. This page explains the design and experiment boundaries.

Start with **explicit skills**. A higher-level policy chooses an available
skill and its arguments. The motor layer owns the movement, contact physics
and transitions. A caller can use a fixed schedule, a human choice or a
learned policy with the same body. The interface assigns no reward and
keeps no history of success or disappointment.

## Why keep explicit skills?

A failed restart once looked like a problem with pushing. From the same
262 poses, an abrupt restart failed every time and a short planned
transition let the very same Classic weights return uphill 219 times.
Keeping [both endings](pause.md#resuming-classic) makes the cause testable.
Keep that ability as we change the system.

- Freeze the motor implementation when studying higher-level learning.
  Fix the schedule and starting states when studying movement.
- Keep the explicit version as a reference and source of demonstrations.
  If discrete choices get in the way, try a learned continuous representation
  inside one skill first, for example pushing. Evaluate it alongside the
  named gaits on matched starts, including transitions into and out of it.
  The other skills and the experiment that calls them can stay intact.
- Defer a unified controller with competing objectives. There is no second
  architecture to maintain today. The recovery planner, recurrent balance
  policy and feedback pushers have different jobs and training procedures.
- Preserve room for discovery. The hand near his head is an observation.
  There is no hand-to-head command. The labels *restrained* and *frantic*
  are interpretations to test with a viewer. Try changing the recovery
  proposals, the push rhythm or the timing of decisions separately.
  Keep [the previous comparison](expression.md) available.

## First decision

Run from the checkout containing [motor.py](../sisyphus/motor.py).
This example makes one choice per settled landing and writes no files.

```sh
uv run --locked python - <<'PY'
from mujoco.rollout import Rollout
from sisyphus.motor import Motor

with Rollout(nthread=4) as pool:
    motor = Motor(pool, 4, seed=300)
    attempt = motor.push()
    for gait in ("braced", "stoic"):
        print(attempt.outcome, attempt.after)
        if attempt.outcome != "landed":
            break
        rise = motor.recover(gait)
        print(gait, rise.outcome, rise.seconds, rise.planning_s)
        if rise.outcome != "handoff":
            break
        attempt = motor.push()
        print(attempt.outcome, attempt.steep_s, attempt.peak_x)
PY
```

Replace the choice of gait at the landing to begin a higher-level
experiment. The caller owns the rollout pool. Use the same thread count in
both constructors. Defaults are 50 kg at 9°, opening Classic, search seed
0, unrestricted recovery and the eight-second support and load check.
Set `mass=38, slope=11` for Steep. The optional opening `gait` and the
argument to `recover` accept `classic`, `braced`, `stoic`, `low` or `thigh`.
Start with Braced and Stoic if the experiment needs repeated falls.
Low can cross the summit on this hill.

For [recovery after losing the boulder](down-recovery.md), set
`recovery_trigger="down"`. The first low head position then yields a
landing even while both bodies are moving. Choose whether to rise into
independent balance or try to resume pushing.

## Contract

`motor.observe()` returns an immutable snapshot. Its `available` tuple
lists valid calls in the current state. Calling an unavailable skill or
passing an unknown gait raises `ValueError` before motion. Availability
means a skill can be *attempted*. The controller gets no guarantee about
the outcome. The body and stone stay in the same live simulation.

| Call | When | When control returns |
| --- | --- | --- |
| `push()` | At contact, after a handoff, or while continuing a push or descent | `landed` before the next search, `summit` at x ≥ 6 m, or `timeout` after 60 simulated seconds |
| `push(seconds)` | As above | Same landing and summit stops, otherwise `elapsed` at the requested positive multiple of 0.02 s |
| `recover(gait)` | Landing | `handoff` after the rise, before the first live push tick, or `no_plan` at the landing |
| `stand()` | Landing with `recovery_trigger="down"` | `balance` after the rise or `no_plan` at the landing |
| `tick()` | Independent balance, push, descent or rise | One live interval, or `landed` before advancing at a recovery decision |
| `pause()` | Heavy Classic below the steeper section, before rollback and with head above the fall threshold | `paused` or `fell_during_pause` after the original five seconds |
| `resume()` | End of a surviving pause | `handoff` after the transfer to Classic, `no_plan` or `failed_transition` |

- A push can be split into calls without restarting the gait clock. The
  same gait continues during the descent. Landing detection runs before
  each control tick. A landing exactly on a time boundary can return on
  the next call with zero additional elapsed time.
- Choose the next gait **before** planning. It drives both private previews
  and live pushes. A rise and a restart transfer each run open loop to
  completion. Neither can be interrupted mid-motion. A handoff says the
  transfer finished. Measure subsequent progress on the next push.
- A failed recovery leaves the live landing and gait intact. A new search
  consumes the next planner samples. Bound retries explicitly since a
  failed search costs wall time and advances zero simulation time.
  A push timeout leaves continuation available. The summit and failures
  of pause or resume end the current experiment with no available calls.
- `pause` is an experimental balance manoeuvre. `resume` uses private
  simulation through the upper slope to select a short transition. Only
  the transition plays out before the caller gets control. The published
  [timing sweep](pause.md) covers the opening climb. Later pauses are
  unvalidated. There is no general rest, wait on the ground, independent
  speed or effort control. Waiting between Python calls freezes simulation
  time. It cannot demonstrate hesitation or refusal.

## What to measure

Each call returns a `Result` with `action`, `outcome`, `before`, `after`,
simulated `seconds`, signed stone `progress_m` and separate wall-clock
`planning_s`. Positions use metres along the slope and velocities use m/s.
The state includes the active push gait and its clock, trigger, head height,
unwrapped torso pitch and instantaneous uphill palm loads in newtons.
These are available observations. Decide which ones an experiment should
give its policy. Keep wall time and private search diagnostics out of its
input.

- A push reports absolute `peak_x` and `steep_s`, time from the start
  of **that call** to crossing x = 4.21 m from below, or `None`. A full
  climb followed by a rollback can have nearly zero net progress. Preserve
  the crossing, peak, terminal outcome and the landing separately.
- A recovery reports `requested_gait`. Check the outcome and `after.gait`
  to see whether it took effect. With a [recovery preference](evaluation.md#style-and-exploration)
  supplied to the constructor, `motion` records the selected roll or direct
  rise. A restart reports its selected `transition`.
- Account for variable durations and every missed decision or retry.
  Count one continuous history per seed. Avoid counting repeated landings
  in one run as independent starts.

For a replay, opt in with `record=True`, then use
`np.savez_compressed("runs/take.npz", **motor.trace())` with NumPy and a
fresh path. Render it with `uv run replay.py --fall-trace runs/take.npz`.
The trace contains live ticks only. A replay trace is unsuitable for
branching. See the [landing snapshot format](evaluation.md) for paired
searches.
