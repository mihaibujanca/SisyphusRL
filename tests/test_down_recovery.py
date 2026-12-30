"""One-climber falls, including a boulder that never comes to rest."""

from mujoco.rollout import Rollout
import mujoco
import numpy as np
import pytest

from sisyphus.cycle import Cycle
from sisyphus.evaluate_down import trial
from sisyphus.motor import Motor
from sisyphus.recovery import StandSearch


@pytest.fixture
def pool():
    with Rollout(nthread=3) as workers:
        yield workers


@pytest.mark.parametrize("phase", ["push", "slide", "catch", "balance"])
@pytest.mark.parametrize("pelvis,stone", [(1.4, -5.0), (-2.2, 3.8), (0.0, 0.0)])
def test_first_down_sample_yields_without_advancing(pool, phase, pelvis, stone):
    c = Cycle(pool, 3, seed=100, mass=50, recovery_trigger="down")
    b = c.body
    d = b.data
    c.phase = phase
    c.attempt.peak = 4.0
    d.qpos[13] = -8.0
    d.qpos[1] = 0.15
    d.qvel[0], d.qvel[13] = pelvis, stone
    mujoco.mj_forward(b.model, d)
    state = np.r_[d.time, d.qpos, d.qvel, d.ctrl]
    c.step(stop_at_landing=True)
    assert (c.phase, c.trigger) == ("landed", "fall")
    np.testing.assert_array_equal(np.r_[d.time, d.qpos, d.qvel, d.ctrl], state)


def test_being_still_does_not_trigger_when_upright(pool):
    c = Cycle(pool, 3, seed=100, mass=50, recovery_trigger="down")
    c.phase = "catch"
    c.quiet = c.settle_steps
    c.step(stop_at_landing=True)
    assert c.phase == "catch"
    with pytest.raises(ValueError, match="recovery_trigger"):
        Motor(pool, 3, seed=100, recovery_trigger="unknown")


def test_stand_after_escape_and_rearm_without_stopping_the_stone(pool):
    old, control = trial(pool, 3, 100, "settled", record=True)
    assert old["outcome"] == "missed_trigger"
    row, motor = trial(pool, 3, 100, "stranded", record=True)
    assert row["request_s"] == 4.0
    assert row["stone_ahead_m"] < -3 and row["stone_vx"] < -1
    assert row["held"] and row["final_head_m"] >= 1.28
    assert row["final_stone_ahead_m"] < row["stone_ahead_m"] - 10
    frames = motor.trace()["frames"]
    np.testing.assert_array_equal(frames[:200], control.trace()["frames"][:200])
    np.testing.assert_allclose(np.diff(frames[:, 0]), 0.02, atol=1e-10)
    assert motor.observe().phase == "balance"
    assert motor.tick() == "elapsed"
    b = motor._cycle.body
    b.data.qpos[1] = 0.1
    mujoco.mj_forward(b.model, b.data)
    assert motor.tick() == "landed"
    assert motor.observe().available == ("recover", "stand")


def test_no_plan_preserves_the_moving_state(pool, monkeypatch):
    motor = Motor(pool, 3, seed=118, recovery_trigger="down")
    before = motor.push().after
    assert before.phase == "landed" and abs(before.body_vx) > 0.45 and abs(before.stone_vx) > 0.3
    monkeypatch.setattr(StandSearch, "find", lambda *a, **kw: None)
    result = motor.stand()
    assert result.outcome == "no_plan" and result.after == before


def test_down_on_slippery_ground_plans_privately_from_a_moving_body(pool):
    motor = Motor(pool, 3, seed=100, recovery_trigger="down")
    request = motor.push()
    c = motor._cycle
    assert request.after.trigger == "fall" and request.after.stone_vx < -1
    friction = c.body.model.geom_friction.copy()
    predicted = c._recovery_body()
    assert predicted is not c.body and predicted.model is not c.body.model
    np.testing.assert_array_equal(c.body.model.geom_friction, friction)
    assert motor.observe() == request.after
    assert c.begin_stand()
    assert motor.observe().time_s == request.after.time_s
    for _ in range(c.descent_steps):
        assert motor.tick() == "elapsed"
    np.testing.assert_array_equal(c.body.data.qpos, predicted.data.qpos)
    np.testing.assert_array_equal(c.body.model.geom_friction, predicted.model.geom_friction)
    while c.phase == "rise":
        motor.tick()
    assert c.phase == "balance"
