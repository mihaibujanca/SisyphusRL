# SisyphusRL

Suppose you taught Sisyphus to push the stone on a hill where he could
reach the top. Then, one day, you changed the hill.

How many times would he have to fall before he stopped expecting to make it?

![Sisyphus climbs, falls with the stone, gets back to his knees and pushes again](docs/cycle.jpg)

SisyphusRL is an art project about what, if anything, Sisyphus learns
from repetition. The gods can oblige him to keep pushing. That leaves
quite a lot undecided about what he expects to happen on the next attempt.

An [early version](https://github.com/mihaibujanca/SisyphusRL/tree/3081f7471677270f566c151a48c40b55426226bb) let him keep a value function
trained on the kinder hill. You could watch the reward he expected and
the reward he received pull apart. In the current version the interesting
moment is often down at the bottom, when he's got a foot stuck under the
stone and is trying to work out what to do with his elbows.

## Play with the motor skills

On macOS, double-click [Playground.command](Playground.command). Or run
`uv run --locked python playground.py` from this checkout with Python 3.12
and Tk. Press **⌘ Return** to run the example beside the simulation.
Try changing `motor.push(4)` to `motor.push(6.08)`, then `motor.push(6)`.
Watch what a difference 80 milliseconds makes to his balance.

The [Python API reference](docs/api.md) is also in the window under
**API guide**. Variables survive between runs. Scrub the timeline to
inspect a movement. New commands continue from the live end of the take.
The playground runs trusted local Python and keeps the trace in memory.
No videos are saved automatically.

## Watch a run

With Python 3.12, [uv](https://docs.astral.sh/uv/) and FFmpeg with libx264,
run either command from the repository root. The weights are included.

```sh
uv run replay.py heavy
uv run replay.py steep
```

**Heavy** gives him 50 kg on a 9° slope. Watch how much ground he can
lose *after* getting up. **Steep** gives the same controller 38 kg at
11°. He tends to land face down and has to get his knees under him.
Each film follows four falls in one continuous MuJoCo simulation, with
no cuts or resets. Both start from seed 100.

The commands print MP4 paths under `runs/replays/`. Planning takes time.
Playback is at simulation speed. Add `--debug-roll` to mark the stone.

Run `uv run replay.py pause resume` to see two endings to the same pause.
He stands with one hand against his head for several seconds. In the first
take he falls when he tries to push again. In the second he gets both hands
back on the stone and continues uphill. The [timing experiment](docs/pause.md)
shows how much depends on where in the stride he stops.

To change who or what brings him down, try these shorter takes.

```sh
uv run replay.py normal fatigue divine slip combined
```

In *Fatigue*, the work he's done eats into the force his joints can exert.
In *Divine*, something pushes the stone back. In *Combined*, the hill
steepens and he loses his footing as the stone turns. [All five takes](docs/replays.md#saved-modes)
use the same pushing policy.

## The experiments

The idea is to keep the hill, the goal and the rewards fixed, then vary
what goes on inside Sisyphus. The summit has to matter to him. If every
uphill metre pays well enough, a little stretch of hill he can cover
over and over might suit him perfectly.

One biological starting point is the idea of a dopamine signal tracking
a discrepancy between what was expected and what happened. In a simulation
we can play with that discrepancy. We can make a good surprise last all
the way up the hill and a bad one wear off by the time he hits the ground.

### Variations to try

- **Memory.** One Sisyphus remembers every fall. Another remembers just
  enough of the last ascent to know it was going well.
- **Mood.** Give him a running estimate of how well things have been going.
  Let it bias what he expects from the next step. Does his confidence
  settle, or does he swing between overestimating and underestimating
  what he can do?
- **Anticipation.** He knows the stone will roll back. Does he brace
  differently if he can predict exactly when? What if he's very confident
  in a poor estimate?
- **Compulsion.** Give him enough experience to know the summit is out
  of reach. In one version he must keep trying. In another he can stop.

How much of the difference can you see in the movement alone? A pause
under the stone, a scramble, or the way he puts his hands back can make
the same task look frantic, stoic or very funny.

## How the loop works

In the reference replays the decision to try again is built in. There
is no learned expectation of the summit yet. For experiments, the
[motor interface](docs/motor.md) gives control back at a landing, before
Sisyphus starts to get up. Choosing how he will push can change how he
lands on the next fall.

1. [Classic](sisyphus/push.py) reads the body, stone and palm forces and
   commands ten joint servos 50 times a second.
2. [The hill](sisyphus/reversals.py) changes grip. [Cycle](sisyphus/cycle.py)
   switches between pushing, sliding, coming to rest and getting up.
3. At each landing a [planner](sisyphus/handoff.py) tries possible rises
   in copies of the scene. It previews eight seconds of pushing before
   accepting a plan. The rise runs without feedback, then Classic takes over.

[Try a decision](docs/motor.md#first-decision) or see [which choices work
reliably](docs/motor-inventory.md). The explicit skills remain available
as controls and as sources of examples for future motor learning.

For a different take, [choose among verified recoveries](docs/evaluation.md#style-and-exploration).
A preference can favour a direct rise, a roll, a quick return or less
ground lost. A separate exploration setting controls how often he tries
another available move.

[Can he look more frantic at the same uphill pace?](docs/expression.md)
This experiment compares the abruptness of his movements across both
getting up and pushing.

The [control audit](docs/audit.md) covers early falls, the effect of
previous rolls on guided movement and the limits of the preview.
The [selected sequence](docs/replays.md#four-falls-and-recoveries) varies the
guides and cadence deliberately. Run it with `uv run replay.py sequence`.

## Run a comparison

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked python -m sisyphus.evaluate_falls runs/check --free --handoff hold --mass 50 --slope 9 --seeds 100 101 --falls 1
uv run replay.py --fall-trace runs/check/100.npz
```

Choose a fresh output directory for each batch. Compare `falls.csv` with
the footage. Getting up, pushing a metre and reaching the upper hill are
separate events. Use `--mass 38 --slope 11` for Steep. Both reference runs use
`--free --handoff hold`. Omitting those flags selects the older guided experiment.

- [Results, measurement and branching from the same landing](docs/evaluation.md)
- [Push styles and training](docs/pushing.md) · [Recovery experiments](docs/recovery.md) · [Research notes](LITERATURE.md)
- [Handover](HANDOVER.md) · [Open questions](TODO.md) · [Development guide](AGENTS.md)
