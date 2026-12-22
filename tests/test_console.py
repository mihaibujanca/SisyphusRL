import pytest
from mujoco.rollout import Rollout

from sisyphus.console import EXAMPLES, Session


@pytest.fixture
def session():
    with Rollout(nthread=4) as pool:
        yield Session(pool, 4)


def test_persistent_session_shows_expressions_and_keeps_movement_after_error(session):
    assert session.run("x = 2\nprint(x)\nx + 1") == "2\n3"
    assert session.run("_ * x") == "6"
    assert "SyntaxError" in session.run("if")
    assert "unavailable" in session.run("motor.push(x)\nmotor.resume()")
    assert session.motor.observe().time_s == 2
    assert "ValueError" in session.run("reset(mass=-10)")
    assert session.motor.observe().time_s == 2
    assert "pause" in session.run("motor.observe()")
    assert session.run("motor.trace()['frames'].shape") == "(100, 33)"


def test_restart_reuses_parameters(session):
    assert not session.run('reset(seed=123, mass=38, slope=11, gait="stoic")')
    initial = session.motor.observe()
    session.run("motor.push(2)")
    assert not session.run("restart()")
    assert session.motor.observe() == initial
    assert session.config["mass"] == 38


@pytest.mark.parametrize(
    "name,phase",
    [
        ("Pause and resume", "push"),
        ("Choose the next gait", "landed"),
        ("Change the hill", "landed"),
        ("Try a different rise", "push"),
        ("Cross the summit", "summit"),
    ],
)
def test_examples(session, name, phase):
    output = session.run(EXAMPLES[name])
    assert "Traceback" not in output
    assert session.motor.observe().phase == phase
    assert session.motor.trace()["frames"].shape[0] > 100
