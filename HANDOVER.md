# Low-level control handover

GitHub defaults to `main`. The two [reference
runs](README.md#watch-a-run) use frozen Classic, unrestricted recovery
search and the eight-second `hold` preview. The earlier selected
demonstration is preserved in [replays](docs/replays.md) and at
`milestone-four-recoveries`.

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

The [audit fixes](docs/audit.md) preserve both four-fall runs. Test
[matched landings](docs/evaluation.md#movement-diversity) with
`--free --search-seed N` or `--guide NAME`. The two options vary recovery
without changing the fall. The search seed defaults to zero.

On the first back landing from seed 100, twelve searches found twelve
backward rolls. On the front landing from seed 138, Quick and Brace both
worked. Brace spent an extra second getting up and reached the upper
hill sooner. See [the clips](TODO.md#clips-worth-keeping).

Next, look for a second way out from under the stone on back landings.
Keep the roll available. Compare strategies on the same saved landing
and reserve new starts for testing. For later decisions, use
[restore](docs/evaluation.md#reusing-a-landing). It also restores the
planner RNG, so change it after restoring if varying proposals.

## Where higher-level work fits

[Cycle.step](sisyphus/cycle.py) currently switches between pushing, sliding,
catching and rising. A future controller can start by choosing a recovery
from the current body and stone state. Keep Classic and the simulator
fixed for that comparison. Account for planning cost and the current
open-loop execution of the rise when evaluating a learned alternative.
See [TODO.md](TODO.md) for the early-fall issue and aesthetic questions.
