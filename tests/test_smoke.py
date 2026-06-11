"""Smoke tests pinned to the verified scripted-baseline behavior."""

import mujoco
import numpy as np
import pytest

from sisyphus import SisyphusEnv


@pytest.fixture()
def env():
    e = SisyphusEnv(max_steps=3000)
    yield e
    e.close()


def test_spaces(env):
    obs, info = env.reset(seed=0)
    assert obs.shape == (35,) and np.all(np.isfinite(obs))
    assert env.action_space.shape == (10,)


def test_determinism(env):
    obs1, _ = env.reset(seed=0)
    tr1 = [env.step(np.zeros(10))[0] for _ in range(50)]
    obs2, _ = env.reset(seed=0)
    tr2 = [env.step(np.zeros(10))[0] for _ in range(50)]
    assert np.allclose(obs1, obs2)
    assert np.allclose(np.stack(tr1), np.stack(tr2))


def test_scripted_push(env):
    """The frozen baseline: >= 25 s upright, >= 1.5 m of boulder progress."""
    env.reset(seed=0)
    a = np.zeros(10)
    t_end, info = 0, {}
    for t in range(1500):
        _, _, term, trunc, info = env.step(a)
        t_end = (t + 1) * env.dt
        if term or trunc:
            break
    assert t_end >= 25.0, f"fell at {t_end:.1f} s"
    assert info["ball_progress"] >= 1.5, f"progress {info['ball_progress']:.2f} m"


def test_sisyphus_reset(env):
    """Summit event: boulder teleports back to the hands, humanoid re-centered."""
    env.reset(seed=0)
    a = np.zeros(10)
    for _ in range(50):  # settle into the push
        env.step(a)
    env.data.qpos[env.qadr["ball_x"]] = 7.91
    mujoco.mj_forward(env.model, env.data)
    _, _, term, _, info = env.step(a)
    assert info["boulders"] == 1
    assert abs(env.data.body("torso").xpos[0]) < 0.1
    d = env.data.qpos[env.qadr["ball_x"]] - env.data.body("torso").xpos[0]
    assert 0.95 < d < 1.6, f"ball respawn distance {d:.2f}"
    assert not term
