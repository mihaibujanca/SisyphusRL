import mujoco
from mujoco.rollout import Rollout
import numpy as np
import pytest

from sisyphus.balance import make_policy
from sisyphus.evaluate_rise import recover
from sisyphus.rise import ENTRY_STEPS, RisePolicy, fallen_side, knock_down
from sisyphus.stand import StandEnv
from sisyphus.train_rise import Search


@pytest.mark.parametrize("side", ["front", "back"])
def test_fallen_handoff_continues_same_simulation(side):
    env = StandEnv(side)
    env.reset(seed=13)
    b = env.body
    policy = make_policy(b, np.zeros((26, 10)))
    time = b.data.time
    assert fallen_side(b) == side
    plan = np.tile(b.standing_action, (7, 1))
    row = recover(b, plan, policy)
    assert b.data.time == pytest.approx(time + 7*b.dt + 4)
    assert row["handoff_relative"] < 0.95
    assert not row["recovered"]


def test_parallel_search_matches_direct_rollout():
    env = StandEnv("back")
    env.reset(seed=31)
    b = env.body
    d = b.data
    policy = make_policy(b, np.zeros((26, 10)))
    initial = np.r_[d.time, d.qpos, d.qvel]
    target = np.random.default_rng(42).uniform(-1, 1, (1, 10))
    with Rollout(nthread=1) as pool:
        search = Search(b, policy, pool, 1)
        end = search.advance(initial[None], target, 7)
        height = search.height(end)[0]
    for _ in range(7):
        b.advance(target[0])
    np.testing.assert_allclose(end[0], np.r_[d.time, d.qpos, d.qvel], atol=1e-8)
    assert height == pytest.approx(b.head_height)


def test_landing_selects_only_initial_target(tmp_path):
    path = tmp_path / "policy.npz"
    plan = np.zeros((7, 10))
    obs = np.array([np.zeros(26), np.ones(26)])
    np.savez(path, plan=plan, obs=obs, entries=np.ones((1, 10)), labels=[0, 1])
    policy = RisePolicy(path)
    np.testing.assert_array_equal(policy.select(obs[0]), plan)
    adapted = policy.select(obs[1])
    np.testing.assert_array_equal(adapted[:ENTRY_STEPS], np.ones((ENTRY_STEPS, 10)))
    np.testing.assert_array_equal(adapted[ENTRY_STEPS:], plan)


def test_no_residual_push_during_recovery():
    b = StandEnv().body
    policy = make_policy(b, np.zeros((26, 10)))
    assert fallen_side(b) is None
    impulse = knock_down(b, policy, 1)
    assert 75 <= abs(impulse) <= 110
    assert not b.data.xfrc_applied.any()
    assert b.data.time == pytest.approx(3.5)
