import mujoco
import numpy as np
import pytest
from mujoco.rollout import Rollout

from sisyphus.balance import make_policy
from sisyphus.disturbances import sample
from sisyphus.humanoid import Humanoid
from sisyphus.reactive import ReactiveRise
from sisyphus.stand import StandEnv
from sisyphus.train_reinforce import BIAS, SCALE, checkpoint, simulate
from sisyphus.train_rise import Search
from sisyphus.transfer import place, touching, transfer_body


@pytest.mark.parametrize("kind", ["clean", "impact", "double", "load", "hold"])
def test_disturbance_bounds_and_seeds(kind):
    b = Humanoid()
    rng = np.random.default_rng(411)
    s = sample(b, rng, 32, kind, start=6)
    same = sample(b, np.random.default_rng(411), 32, kind, start=6)
    np.testing.assert_array_equal(s.forces, same.forces)
    np.testing.assert_array_equal(s.hold, same.hold)
    assert not s.forces[:, 0].any()
    assert not s.forces[:, :, [1, 3, 4, 5]].any()
    assert not s.forces[:6].any() and not s.hold[:6].any()
    assert not s.forces[-1].any()
    if kind == "hold":
        assert 2 <= s.hold.sum() <= 7
    else:
        assert not s.hold.any()
    if kind in ("hold", "clean"):
        assert not s.forces.any()
    elif kind != "double":
        impulse = np.linalg.norm(s.forces.sum(axis=(0, 1))) * b.dt
        low, high = (5, 20) if kind == "load" else (2, 11)
        assert low <= impulse <= high
    else:
        assert np.any(s.forces[12:])


def test_checkpoint_matches_exploratory_policy(tmp_path):
    rng = np.random.default_rng(16)
    path = tmp_path / "policy.npz"
    np.savez(path, gate=rng.normal(size=(8, 27)), head=[0, 0, 1, 1, 0, 1, -1, -1],
             motors=rng.normal(0, 0.1, (2, 27, 10)))
    actor = ReactiveRise(path)
    weights = rng.normal(0, 0.02, (27, 10))
    np.savez(path, **checkpoint(actor, weights))
    trained = ReactiveRise(path)
    for obs in rng.normal(size=(100, 26)):
        x = np.r_[obs, 1]
        j = np.argmax(actor.gate @ x)
        head = actor.head[j]
        if head < 0:
            assert trained.action(obs) is None
        else:
            features = np.r_[obs*SCALE - actor.gate[j, :-1]/(2*SCALE), BIAS]
            expected = x @ actor.motors[head] + features @ weights
            np.testing.assert_allclose(trained.action(obs), np.clip(expected, -1, 1), atol=1e-12)


def test_only_successful_handoffs_pay(tmp_path):
    b = Humanoid()
    path = tmp_path / "policy.npz"
    np.savez(path, gate=np.zeros((1, 27)), head=[-1], motors=np.zeros((1, 27, 10)))
    actor = ReactiveRise(path)
    states = np.tile(np.r_[b.data.time, b.data.qpos, b.data.qvel], (2, 1))
    states[1, 2] = 0.1
    balance = make_policy(b, np.zeros((26, 10)))
    with Rollout(nthread=1) as pool:
        sim = Search(b, balance, pool, 1)
        sim.handoff = lambda states: np.ones(len(states), dtype=bool)
        reward = simulate(sim, actor, np.zeros((1, 27, 10)), states,
                          np.zeros((2, 32, 6*b.model.nbody)), np.zeros((2, 32), bool))
        np.testing.assert_array_equal(reward, [[1, 0]])
        sim.handoff = lambda states: np.zeros(len(states), dtype=bool)
        reward = simulate(sim, actor, np.zeros((1, 27, 10)), states,
                          np.zeros((2, 32, 6*b.model.nbody)), np.zeros((2, 32), bool))
        np.testing.assert_array_equal(reward, [[0, 0]])


@pytest.mark.parametrize("side", ["front", "back"])
def test_boulder_is_physical_and_hidden(side):
    env = StandEnv(side)
    env.reset(seed=28)
    b = transfer_body()
    place(b, env.body.data, 0.25)
    m, d = b.model, b.data
    np.testing.assert_array_equal(b.observe(), env.body.observe())
    assert m.body("ball").mass[0] == pytest.approx(38)
    assert not touching(b)
    ball = m.geom("ball").id
    assert min(mujoco.mj_geomDistance(m, d, g, ball, 5, None)
               for g in range(1, ball)) == pytest.approx(0.25)
    x = d.joint("ball_x").qpos[0]
    b.advance(b.standing_action)
    assert d.joint("ball_x").qpos[0] < x
    assert m.opt.gravity[0] == env.body.model.opt.gravity[0]
