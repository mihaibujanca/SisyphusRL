# Working on SisyphusRL

Read [README.md](README.md) for the artistic questions and reference runs, [HANDOVER.md](HANDOVER.md)
for active work and [TODO.md](TODO.md) for deferred ideas. Check the branch and
worktree before editing. GitHub defaults to `main`. A separate checkout
may still have the older controller and local edits. Check its commit
before assuming it matches the remote.

Keep the artistic question visible when designing an experiment. Distinguish
changes to the world, the body, the goal and what the agent learns or remembers.
When comparing internal mechanisms, hold the other conditions fixed. Describe
what a viewer can observe separately from any biological interpretation.

## Local workflow

- Use Python 3.12 and `uv sync --locked` from the repository root. Tests
  and simulations run on CPU. The standalone `uv run replay.py` script
  has its own pinned dependencies and needs FFmpeg with libx264.
- For a control change, start with `uv run --locked pytest -q tests/test_cycle.py tests/test_evaluate_falls.py`.
  Run `uv run --locked pytest -q` for the full suite. If Ruff is installed,
  use `ruff check .` and format the Python files you touch.
- Use fresh directories under `runs/`. Never rely on ignored local runs
  for a documented quick start or a regression test. Keep generated movies,
  checkpoints and raw trial dumps out of Git. The small reference weights
  in `policies/` and stride in `references/` are versioned inputs.
- Keep the two baselines reproducible. Make experimental changes selectable.
  If replacing a checkpoint deliberately, document how it was trained and
  compare it against the previous weights on the same starts.

## Control boundaries

- [Humanoid](sisyphus/humanoid.py) maps ten normalized actions to servo
  targets at 50 Hz. The simulator integrates ten 2 ms substeps per action.
  Coordinates are relative to the slope. Gravity supplies the base incline.
- For higher-level experiments call [Motor](sisyphus/motor.py) through
  the [explicit skill interface](docs/motor.md). Leave the automatic
  reference runs intact. Keep policy memory and rewards outside the motor
  layer. Record traces only when needed.
- [Cycle](sisyphus/cycle.py) owns the live phase transitions. Use
  `Cycle(pool, threads, seed=100, mass=50, slope=9, handoff="hold")` for
  the heavy reference. One `step()` advances one control tick. The optional
  `stop_at_landing=True` yields before planning without an extra tick.
  Keep the body, stone and contacts continuous between skills.
- Search may branch in private data. The live body receives motor targets
  only. Distinguish environment interventions, planner checks, live metrics
  and learned rewards. Prefer task outcomes over prescribing a joint sequence.
- `--free --handoff hold` selects the uncurated baseline in the evaluator.
  `sequence` uses selected guides and cadence changes. Keep curated examples
  separate from reported success rates. Leave the rotation marker off in
  presentation footage.

## Comparing experiments

Use matched seeds and a fixed Classic checkpoint. Count missed triggers and
failed searches. Report first falls by starting pose and later falls separately.
Measure recovery, progress and time independently. Use [the evaluation
guide](docs/evaluation.md) for snapshot formats and denominator definitions.
Update the handover when the baseline changes and put deferred ideas in TODO.
