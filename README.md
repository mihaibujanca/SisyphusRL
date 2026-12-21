# SisyphusRL

A planar humanoid pushes a stone almost to the summit. The stone rolls back,
they fall together, and he has to get up under the load and start again.
One MuJoCo simulation runs through the whole sequence.

![One continuous climb, fall, rise and return to the stone on the 11° hill](docs/cycle.jpg)

The project is about hierarchical control. The current milestone gives a
future high-level policy two reproducible settings for studying **when to
switch skills**. A learned pushing controller and a recovery planner already
work together. The choice of when to switch is still rule-based.

## Watch a run

Use Python 3.12, [uv](https://docs.astral.sh/uv/) and FFmpeg with libx264.
From the repository root, run either command. The weights are included.

```sh
uv run replay.py steep
uv run replay.py heavy
```

| Replay | Stone and base slope | What to watch for |
| --- | --- | --- |
| `steep` | 38 kg at 11° | Four forward falls, getting back onto his knees and regaining contact |
| `heavy` | 50 kg at 9° | Four backward falls, rolling out and fighting to regain lost ground |
| `sequence` | 38 kg at 9° | Earlier curated demonstration with four different restrained recoveries |

Each command prints an MP4 path under `runs/replays/`. The two baselines
use seed 100, the same controller settings on every fall and no position
resets. Planning takes wall time. The videos play at simulation speed.
Add `--debug-roll` to see the stone's rotation marker.

## How the loop works

1. [Classic](sisyphus/push.py) reads body state, relative stone motion
   and palm loads. Every 20 ms it commands ten joint servos.
2. [The hill](sisyphus/reversals.py) steepens near the top. Once the stone
   rolls back, traction drops. [Cycle](sisyphus/cycle.py) restores grip near
   the bottom and waits for the slide to settle.
3. The planner samples recoveries from the actual landing. It [previews
   Classic](sisyphus/handoff.py) in a private simulation for eight seconds.
   It can accept a slow start, even one that initially loses ground.
4. The live body executes the chosen rise open loop. Classic takes over
   with feedback. [Evaluation](sisyphus/assess_rise.py) records getting up,
   pushing one metre and reaching the upper section separately.

## Measure a change

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked python -m sisyphus.evaluate_falls runs/check --free --handoff hold --mass 50 --slope 9 --seeds 100 101 --falls 1
uv run replay.py --fall-trace runs/check/100.npz
```

Choose a fresh output directory for each batch. Inspect `falls.csv` alongside
the video. Use `--mass 38 --slope 11` for the other baseline. Keep `--free
--handoff hold` explicit. The evaluator's defaults reproduce the older
guided experiment.

| Baseline | First climb to upper section | Returned there after a fall |
| --- | ---: | ---: |
| 50 kg at 9° | 63/64 | 61/64 |
| 38 kg at 11° | 59/64 | 12/12 |

The 64 starts vary the initial arm angles on seeds 100–163. The smaller
return sample uses seeds 100–111. The upper section starts at 4.21 m.
At 50 kg, 37 of the 61 successful returns were still downhill of the
handoff point after 3.5 seconds.

**Current limits.** Early falls can leave him in push mode. The planner
needs a simulator at each landing, and the chosen rise cannot adapt to a
new disturbance mid-motion. Backward rolls dominate the heavy baseline.
The next experiment is movement diversity on matched landings.

## Project guide

- [Handover](HANDOVER.md) and [open questions](TODO.md)
- [Evaluation, slope and mass comparisons, branching from landings](docs/evaluation.md)
- [Push styles, checkpoints and training](docs/pushing.md)
- [Balance and recovery experiments](docs/recovery.md) and [research notes](LITERATURE.md)
- [Selected replays, reversal modes and the earlier demo](docs/replays.md)
- [Development guide](AGENTS.md)
