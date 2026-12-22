import numpy as np
import pytest
from mujoco.rollout import Rollout

from sisyphus.cycle import Cycle
from sisyphus.motor import Motor
from sisyphus.pause import run
from sisyphus.push import STYLES


@pytest.fixture
def pool():
    with Rollout(nthread=4) as workers:
        yield workers


def test_explicit_classic_matches_automatic_cycle_tick_for_tick(pool):
    motor = Motor(pool, 4, seed=100, record=True)
    opening = motor.push()
    assert opening.outcome == "landed"
    assert opening.after.available == ("recover",)
    assert opening.after.trigger == "rollback"
    assert opening.steep_s and opening.steep_s < opening.seconds
    rise = motor.recover("classic")
    assert rise.before == opening.after
    assert rise.outcome == "handoff" and rise.after.gait_s == 0
    assert rise.planning_s > 0
    assert motor.push(1).outcome == "elapsed"
    frames = motor.trace()["frames"]
    auto = Cycle(pool, 4, seed=100, mass=50, handoff="hold")
    d = auto.body.data
    for frame in frames:
        auto.step()
        np.testing.assert_array_equal(frame, np.r_[d.time, d.qpos, d.qvel])
    assert len(frames) == round((opening.seconds + rise.seconds + 1) / 0.02)


def test_failed_plan_can_be_retried_without_extra_physics_or_gait_switch(pool, monkeypatch):
    motor = Motor(pool, 4, seed=118)
    first = motor.push()
    assert first.after.trigger == "fall"
    with pytest.raises(ValueError):
        motor.push()
    with pytest.raises(ValueError):
        motor.recover("unknown")
    with monkeypatch.context() as patch:
        patch.setattr(Cycle, "plan_recovery", lambda _: None)
        fail = motor.recover("braced")
        assert fail.outcome == "no_plan" and fail.seconds == 0
        assert fail.before == fail.after == first.after
        assert fail.requested_gait == "braced" and fail.after.gait == "classic"
    result = motor.recover("stoic")
    assert result.outcome == "handoff" and result.after.gait == "stoic"
    with np.load(STYLES["stoic"]) as checkpoint:
        for actor in (motor._cycle.attempt.actor, motor._cycle.search.push):
            np.testing.assert_array_equal(actor.weights, checkpoint["weights"])
    assert result.after.available == ("push",)
    again = motor.push()
    assert again.outcome == "landed" and again.steep_s is not None


def test_pause_and_transfer_match_standalone_without_running_future_climb(pool):
    motor = Motor(pool, 4, seed=180, record=True)
    motor.push(1.4)
    motor.push(2.6)
    pause = motor.pause()
    assert pause.after.available == ("resume",)
    assert pause.seconds == 5
    with pytest.raises(ValueError):
        motor.push()
    transfer = motor.resume()
    assert transfer.seconds == 1 and transfer.after.time_s == 10
    assert transfer.transition == "long" and transfer.after.gait_s == 0
    row, trace = run(180, 4, film=True, resume_classic=True)
    push = motor.push(row["classic_s"])
    assert push.progress_m == pytest.approx(row["progress_m"])
    assert push.steep_s == row["classic_s"]
    np.testing.assert_array_equal(motor.trace()["frames"], trace["frames"])
    assert list(motor.trace()["phase"]).count("pause") == 250


@pytest.mark.parametrize("seed,at,reason", [(180, 6, "fell_during_pause"), (257, 2, "no_plan")])
def test_pause_failures_end_explicitly(pool, seed, at, reason):
    motor = Motor(pool, 4, seed=seed)
    motor.push(at)
    result = motor.pause()
    if result.outcome == "paused":
        result = motor.resume()
        assert result.seconds == 0
    assert result.outcome == reason
    assert result.after.available == ()
    with pytest.raises(ValueError):
        motor.resume()


def test_action_bounds_and_opt_in_recording(pool):
    motor = Motor(pool, 4, seed=100, mass=38, slope=11)
    assert motor.observe().available == ("push",)
    for action in (motor.pause, motor.resume, lambda: motor.recover("classic")):
        with pytest.raises(ValueError):
            action()
    for seconds in (0, -1, 0.012, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            motor.push(seconds)
    assert motor.observe().time_s == 0
    assert motor.push(0.02).seconds == 0.02
    with pytest.raises(ValueError):
        motor.trace()


def test_summit_is_terminal_and_distinct_from_reaching_the_steep_section(pool):
    motor = Motor(pool, 4, seed=180, gait="low")
    assert motor.observe().available == ("push",)
    result = motor.push()
    assert result.outcome == "summit" and result.steep_s < result.seconds
    assert result.after.stone_x >= 6 and not result.after.available
    with pytest.raises(ValueError):
        motor.push()
