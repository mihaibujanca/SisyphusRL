# Low-level control handover

GitHub defaults to `main`. The two [reference
runs](README.md#watch-a-run) use frozen Classic, unrestricted recovery
search and the eight-second `hold` preview. The earlier selected
demonstration is preserved in [replays](docs/replays.md) and at
`milestone-four-recoveries`.

## What works

- **Heavy** uses 50 kg at 9°. On 64 starts, 63 got up and 61 returned to
  the upper section. Seed 118 fell before recovery armed. Seeds 138 and
  162 got up and fell again. On a separate continuation of the first 12
  starts, all completed four returns. The 48 landings were all on his back.
- **Steep** uses 38 kg at 11°. All 12 tested starts returned after one
  fall, eight from forward landings. Seed 100 completed four consecutive
  forward recoveries. This is a useful contrast with Heavy.
- [Changing the downhill load at 10°](docs/evaluation.md#varying-the-incline)
  reversed which stone Classic could push. A new incline can change which
  landings occur, even with identical controller weights.

## Next experiment

Read the [audit](docs/audit.md) before comparing guides. Two issues
can distort the comparison. The push controller can miss early falls,
and guided recovery depends on how many times the body has rolled.
Check that equivalent poses one turn apart can use the same guides
before mixing restrained rises with rolls.

Study movement variety before changing the high-level controller. Hold the
landing fixed to distinguish different ways of getting up from the effects
of different falls. A useful pair is seed 138 at 50 kg and 9°. The guided
rise succeeded where unrestricted search lost its footing again.

```sh
uv run --locked python -m sisyphus.evaluate_falls runs/free138 --mass 50 --slope 9 --free --handoff hold --seeds 138 --falls 1
uv run --locked python -m sisyphus.evaluate_falls runs/guided138 --mass 50 --slope 9 --handoff hold --seeds 138 --falls 1
```

Compare the two `138-1.npz` snapshots and render the `138.npz` traces.
For later decisions, use [restore](docs/evaluation.md#reusing-a-landing).
The snapshots include the search generator state. Keep a separate set of
new starts for testing any changes chosen on these examples.

## Where higher-level work fits

[Cycle.step](sisyphus/cycle.py) currently switches between pushing, sliding,
catching and rising. A future controller can start by choosing a recovery
from the current body and stone state. Keep Classic and the simulator
fixed for that comparison. Account for planning cost and the current
open-loop execution of the rise when evaluating a learned alternative.
See [TODO.md](TODO.md) for the early-fall issue and aesthetic questions.
