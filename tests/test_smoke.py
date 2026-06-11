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
    assert obs.shape == (37,) and np.all(np.isfinite(obs))
    assert env.action_space.shape == (10,)


def test_determinism(env):
    obs1, _ = env.reset(seed=0)
    tr1 = [env.step(np.zeros(10))[0] for _ in range(50)]
    obs2, _ = env.reset(seed=0)
    tr2 = [env.step(np.zeros(10))[0] for _ in range(50)]
    assert np.allclose(obs1, obs2)
    assert np.allclose(np.stack(tr1), np.stack(tr2))


def test_scripted_push(env):
    """The scripted baseline pushes, stalls, survives the rollback, and the
    boulder comes to rest at the chock: one full cycle inside 30 s."""
    env.reset(seed=0)
    a = np.zeros(10)
    t_end, info = 0, {}
    for t in range(1500):
        _, _, term, trunc, info = env.step(a)
        t_end = (t + 1) * env.dt
        if term or trunc:
            break
    assert t_end >= 29.9, f"fell at {t_end:.1f} s"
    assert info["best_x"] >= 1.8, f"best_x {info['best_x']:.2f} m"
    assert info["attempts"] >= 2, "no full push-rollback-rest cycle in 30 s"


def test_doomed_rollback(env):
    """Fatigued near the summit, the boulder must stall and come back down."""
    env.reset(seed=0)
    shift = 6.5 - env.data.qpos[env.qadr["ball_x"]]
    env.data.qpos[env.qadr["root_x"]] += shift
    env.data.qpos[env.qadr["ball_x"]] = 6.5
    mujoco.mj_forward(env.model, env.data)
    env.controller.notify_boulder(world_dx=shift)
    env.controller.stamina = 0.3
    env.hwm = 6.5
    a = np.zeros(10)
    max_x, min_x = 6.5, 6.5
    for _ in range(1000):  # 20 s; keep stepping through any termination
        env.step(a)
        bx = env.data.qpos[env.qadr["ball_x"]]
        max_x, min_x = max(max_x, bx), min(min_x, bx)
    assert max_x < 7.9, f"summited at {max_x:.2f} m — the doom is not real"
    assert min_x < 3.0, f"boulder only fell back to {min_x:.2f} m"


def test_ratchet_no_refund(env):
    """Rollback is never refunded; a new attempt re-arms the ratchet."""
    env.reset(seed=0)
    a = np.zeros(10)
    for _ in range(50):
        env.step(a)
    # boulder up the hill: the ratchet pays once for the new ground
    env.data.qpos[env.qadr["ball_x"]] = 3.0
    env.data.qvel[env.root_dadr["ball_x"]] = 0.0
    mujoco.mj_forward(env.model, env.data)
    env.step(a)
    assert env.hwm >= 3.0
    att0 = env.attempts
    # send it rolling back: cumulative reward must not be a refund
    env.data.qvel[env.root_dadr["ball_x"]] = -0.5
    roll_r = []
    for _ in range(50):
        _, r, _, _, _ = env.step(a)
        if env.data.qvel[env.root_dadr["ball_x"]] < -0.05:
            roll_r.append(r)
    assert len(roll_r) > 10
    assert sum(roll_r) >= -0.5, f"rollback refunded: {sum(roll_r):.2f}"
    # the boulder settles at the chock -> new attempt, hwm re-armed low
    info = {}
    for _ in range(500):
        _, _, _, _, info = env.step(a)
        if info["attempts"] > att0:
            break
    assert info["attempts"] == att0 + 1, "boulder never came to rest"
    hwm0 = env.hwm
    assert hwm0 < 2.0, f"ratchet not re-armed: hwm {hwm0:.2f}"
    # the fresh attempt accrues new ratchet reward (hwm rises again)
    for _ in range(750):
        env.step(a)
    assert env.hwm > hwm0 + 0.02, f"no fresh progress: {env.hwm:.3f} vs {hwm0:.3f}"
