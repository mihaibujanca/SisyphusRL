# Control and evaluation audit

Reviewed the continuous loop at `f6063e5`, from the first push through
rollback, planning, handoff, measurement and replay. The question was
whether we can change how Sisyphus decides what to do and still tell
what caused a difference on screen. The older standalone trainers and
their published scores were outside this pass.

## 1. A fall can leave the push controller running indefinitely

**Fixed for settled falls.** At 50 kg and 9°, seed 118 fell at 2.98 s
after advancing just 9 mm. The old controller was still pushing at 65 s.
The [rollback trigger](../sisyphus/reversals.py) only tracked the peak
above x = 3 m and required over 2 m of progress.

[Cycle.step](../sisyphus/cycle.py) now checks for a low head and slow
pelvis and stone for 0.18 s while pushing. It can start a recovery in
place without changing grip. A normal rollback still takes priority.
Seed 118 starts recovery at 3.70 s and reaches the upper hill at 32.86 s.
A moving or unsettled fall can still time out.

```sh
uv run --locked python -m sisyphus.evaluate_climb --mass 50 --slope 9 --start 118 --count 1
uv run --locked python -m sisyphus.evaluate_falls runs/early --mass 50 --slope 9 --free --handoff hold --seeds 118 --falls 1 --seconds 65
```

The [evaluator](../sisyphus/evaluate_falls.py) records a failed return
as `fell`. With attempts remaining, the next landing starts another row.
Seeds 138 and 162 fell after their first rise, then returned on the second.

## 2. A previous roll can disqualify an otherwise identical guided rise

**Fixed.** [LoadedRise.refine](../sisyphus/loaded.py) used the raw pitch
for pose error, candidate selection and a gate around 0.28 radians.
MuJoCo keeps counting turns. At the second Heavy landing the pitch is
−7.85 radians, physically equivalent to about −1.57.

I branched the 38 kg, 9° seed 0 front landing twice. Subtracting one
turn changed geom positions by less than 3 × 10⁻¹⁶ m. The loaded and brace
guides passed on the original. All four failed on the equivalent pose.
The two reference runs use [unrestricted search](../sisyphus/cycle.py),
which already uses sine and cosine to evaluate tilt.

The guided search now subtracts turns completed before the landing from
both the candidate poses and the live guide. The body and recorded motion
retain continuous angles. The [test](../tests/test_evaluate_falls.py) checks
that both guides produce identical commands at 0 and ±1 turn on this pose.

To compare guide selection, run this in the project environment.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from mujoco.rollout import Rollout
from sisyphus.evaluate_falls import Trial, restore

with TemporaryDirectory() as tmp, Rollout(nthread=4) as pool:
    root = Path(tmp)
    Trial(pool, 4, 0, root, screen=True).run(1)
    for turns in (0, -1, 1):
        trial = Trial(pool, 4, 0, root)
        with np.load(root / "0-1.npz") as landing:
            restore(trial, landing)
        body = trial.body
        body.data.qpos[2] += turns * 2 * np.pi
        mujoco.mj_forward(body.model, body.data)
        plans = trial.search.try_guides()
        print(turns, [name for name, plan in plans.items() if plan is not None])
```

## 3. Timeouts looked like landings

**Fixed for new trials.** A 20 ms trial on seed 100 produced a row with
`fall=1` while the head was still 1.47 m high. The diagnostic file could
be passed to [restore](../sisyphus/evaluate_falls.py), which forced the
controller into the catch phase. Rows now record `recovery_requested`.
Restore rejects tagged timeouts and render traces before changing the
simulation. Legacy snapshots lack a tag. Use only old `SEED-FALL.npz`
files with a matching decision row. Keep timeouts in per-start rates.

## 4. The preview assumes the world holds still

**Boundary for future experiments.** [Verification](../sisyphus/handoff.py)
copies the simulator state, replays a proposed rise and runs Classic at
the current grip. It bypasses the live rollback and traction logic. On
seed 100 at 38 kg/9°, 38 kg/11° and 50 kg/9°, the first accepted preview
and live joint positions matched exactly eight seconds after handoff.
A disturbance during the rise or an early change of grip can invalidate
that prediction. Decide explicitly what the planner can foresee before
varying uncertainty. Log the prediction alongside the live result.

## Regression check

After the two control fixes, the four-fall runs for seed 100 still match
all 4,860 Steep and 6,946 Heavy frames exactly on this machine. See
[the evaluation guide](evaluation.md) for updated 50 kg results.
