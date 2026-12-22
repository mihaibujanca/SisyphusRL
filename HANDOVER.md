# Handover to higher-level policy experiments

The low-level milestone is ready for experiments on **choices across
attempts**. Keep the explicit motor skills as the reference. The next
session owns the higher-level policy, its information, memory and reward.
No such policy has been trained yet.

## Start here

Use the checkout containing `sisyphus/motor.py`. On this Mac it is
`~/.codex/worktrees/skills/SisyphusRL` on `codex/motor-skills`.
The checkout under `~/Projects/SisyphusRL` has an older local `main`
and separate work. Verify the branch before editing. GitHub defaults to
`main`. Local milestone commits may be ahead of the remote.

1. Read the [artistic questions](README.md#the-experiments) and the
   [motor interface and design decisions](docs/motor.md). Run its short
   example. It uses no ignored files and creates no videos.
   For an editable run, launch `uv run --locked python playground.py`.
   The [Python API reference](docs/api.md) is also in the window.
2. Keep the existing motor weights, planner and Combined hill fixed.
   Call [Motor](sisyphus/motor.py) from outside the control loop. Use
   `observe()` and each result's `after.available` to decide what to do.
   Preserve [Cycle](sisyphus/cycle.py) and the [reference replays](README.md#watch-a-run)
   as automatic controls.
3. Pick one experimental question before choosing a learning algorithm.
   A useful first comparison is how previous attempts inform the next
   gait choice. Allow Braced and Stoic at the same landing. Compare with
   always choosing each gait, then test whether memory adds anything
   beyond the current body and stone state. This is a proposal. Reward,
   observation and memory design remain open.

## What a decision can change

Open with Classic on Heavy. Call `push()` through the descent to a
landing, `recover(gait)` to plan and rise, then `push()` again. The
landing is the existing physical trigger. The stone may still be moving.
Choosing the gait before the rise matters because the planner tests the
handoff with that gait. Include the rise when timing the choice.
`recover` by itself establishes only a handoff.

On the [original paired comparison](docs/motor-inventory.md) Braced led
to 12 front landings and Stoic to 12 back landings. Using the new interface
on six more matched starts (300–305, search seed 0, four workers) reproduced
the split. Both choices from each opening landing reached the upper
section and yielded another landing, 12/12 attempts. This establishes
an observable consequence for the next decision on this hill. It does
not establish that a history-dependent policy will do better.

- Preserve failures, early falls, retry counts and missed decisions.
  The caller must bound retries. Measure simulated time separately from
  planner wall time. Use [the evaluator](sisyphus/evaluate_gaits.py)
  for scheduled controls and [the measurement guide](docs/evaluation.md)
  for detailed diagnostics.
- The upper section starts at 4.21 m. The summit is at 6 m. Classic,
  Braced and Stoic typically roll back here. Low crossed the summit on
  24/24 opening trials. Decide which gaits and outcomes the artistic
  question calls for. Rewarding progress every metre could make repeating
  the same stretch profitable. A summit-only signal may never occur with
  the two proposed gaits.
- The [five-second pause and return to Classic](docs/pause.md) are
  separately callable. Entry timing matters and the restart looks ahead
  in simulation. The benchmark covers first climbs. No indefinite rest,
  recovery of strength, refusal, speed dial or effort budget exists.
  The [fatigue and backrest idea](TODO.md#high-level-policy-ideas) is open.
- Keep the explicit actions even if a future experiment learns a continuous
  representation within one skill. They supply demonstrations, independent
  comparisons and an easy way to revisit aesthetics. No parallel rewrite
  or new motor training is needed for the first decision experiment.

## Reference runs

The two reference runs use frozen Classic, unrestricted recovery search
and the eight-second `hold` preview. The earlier selected demonstration
is preserved in [replays](docs/replays.md) and at `milestone-four-recoveries`.

- **Heavy** uses 50 kg at 9°. All 64 starts got up, including the early
  fall on seed 118. Of those, 62 returned to the upper section on the first
  recovery. Seeds 138 and 162 fell again and succeeded on the second. On a separate continuation of the first 12
  starts, all completed four returns. The 48 landings were all on his back.
- **Steep** uses 38 kg at 11°. All 12 tested starts returned after one
  fall, eight from forward landings. Seed 100 completed four consecutive
  forward recoveries. This is a useful contrast with Heavy.
- [Changing the downhill load at 10°](docs/evaluation.md#varying-the-incline)
  reversed which stone Classic could push. A new incline can change which
  landings occur, even with identical controller weights.

## Movement diversity

The [original searches](docs/evaluation.md#individual-proposals-and-guides)
found twelve rolls on the same back landing. With the optional
[style selector](docs/evaluation.md#style-and-exploration), a second search
can find a rise without a roll. The body, hill, Classic and support test
stay fixed. Use `--prefer direct --explore 0.3 --handoff hold` for the
mixed take. The [clips](TODO.md#clips-worth-keeping) include the paired
comparison and a continuous four-fall run.

On 12 further back landings, seven had both kinds of rise and five
only had a roll. All returned. The direct rise sometimes sends him
scrambling downhill. The [expression experiment](docs/expression.md) found smoother and sharper
versions of the same roll and push on four landings. The difference
was hard to see. The [stride experiment](docs/expression.md#can-you-still-tell-them-apart-when-the-landing-changes)
varies the gait and response to losing ground independently. The same
pair swapped who rolled on starts 136 and 176.
