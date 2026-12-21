# Low-level control handover

GitHub defaults to `main`. The two [reference
runs](README.md#watch-a-run) use frozen Classic, unrestricted recovery
search and the eight-second `hold` preview. The earlier selected
demonstration is preserved in [replays](docs/replays.md) and at
`milestone-four-recoveries`.

## Where to make the next decision

The [motor inventory](docs/motor-inventory.md) tests all five gaits.
On 12 matched Heavy landings, choosing Braced before planning led to
a front landing on the following fall every time. Choosing Stoic led
to a back landing every time. Both reached another recovery decision.
The [gait evaluator](sisyphus/evaluate_gaits.py) can schedule these
choices without changing the reference runs.

## What works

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

## Where higher-level work fits

[Cycle.step](sisyphus/cycle.py) currently switches between pushing, sliding,
catching and rising. A future controller could rank the verified options in place of
[Preference.choose](sisyphus/choice.py) using the body and stone state. Keep Classic and the simulator
fixed for that comparison. Account for planning cost and the current
open-loop execution of the rise when evaluating a learned alternative.
See [TODO.md](TODO.md) for the remaining aesthetic questions.
