# Standing up after losing the boulder

Can the climber get back to his feet while the stone keeps rolling downhill?
There are two decisions. The first is when to ask for recovery. The second
is what a successful recovery looks like. The caller chooses the goal.

## One climber

```python
from mujoco.rollout import Rollout
from sisyphus.motor import Motor

with Rollout(nthread=4) as pool:
    motor = Motor(pool, 4, seed=100, recovery_trigger="down")
    if motor.push().outcome == "landed":
        result = motor.stand()
        print(result.outcome, result.seconds)
        if result.outcome == "balance":
            for _ in range(250):
                if motor.tick() == "landed":
                    break
```

- With `recovery_trigger="down"`, the first observation of head height below
  60% of standing height yields `landed` before the next 20 ms tick. This
  applies during a push, slide, catch or independent balance. Neither speed,
  boulder position nor contact enters the decision. A rise runs to completion
  before the detector re-arms. The default `"settled"` preserves the reference runs.
- Choose `stand()` to rise into balance. The search simulates the moving
  stone and checks three seconds of balance in a private copy. Head height
  must stay at least 1 m throughout, with at least one foot on the floor and
  head height at least 1.28 m for the last second. After the rise, `tick()`
  continues the existing recurrent balance controller. A new fall yields
  another decision. There is no retrieval skill.
- Choose `recover("classic")` at the same decision to search for a rise
  that leads back into pushing. This still requires a viable handoff to
  the boulder. Either skill can return `no_plan` without advancing live time.
- On reduced grip, both planners first simulate two seconds of continued
  descent with the current gait and the hill's position-dependent return
  of grip. A successful plan plays this interval live as part of the rise.
  The request itself is immediate. The body and stone remain continuous.

## Reproduce the lost-stone comparison

From the repository root, choose fresh output paths.

```sh
uv run --locked python -m sisyphus.evaluate_down runs/solo-check --record
uv run replay.py --fall-trace runs/solo-check/100-stranded.npz --out runs/solo-stranded-film
```

The evaluator varies starting pose over seeds 100–111 with Classic, a 50 kg
stone, a 9° slope and search seed 0. To provoke separation it applies 6,000 N
downhill to the stone from 1.00 to 1.10 s. This severe disturbance is confined
to the evaluator. No policy weights change. The CSV counts every start,
including missed triggers, ineligible starts and failed searches.

| Rule | First recovery request | Held after rising | Median time from request to balance |
| --- | --- | --- | --- |
| Original, observed for up to 8 s | 1/12 | Trigger only | — |
| Down from the start | 12/12 at the first low sample, 1.48–1.56 s | 12/12 | 4.20 s |
| Original until 4 s, then down | 11/11 eligible, immediately at 4 s | 11/11 | 2.24 s |

For the delayed comparison, the original rule must still be waiting at 4 s
and the stone must be at least 3 m behind the pelvis. Seed 111 already
triggered at 2.98 s and is excluded from that comparison. All 11 eligible
climbers were on their backs, 5.26–6.67 m uphill of the stone. The immediate
requests all occurred mid-fall (pose label `other`). Both stand groups had
zero failed searches. A hold requires five further live seconds without a
repeat fall and the same foot contact and 1.28 m height criteria throughout
the final second. Rise times are simulated motion time, excluding search.

These are matched first falls in one stress case. The results establish
that this controller can stand after separation. They leave open how often
separation occurs in ordinary climbs, how other poses recover, and whether
the climber can reach the stone again.
