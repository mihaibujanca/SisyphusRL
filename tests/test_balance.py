import mujoco
import numpy as np
import pytest
from mujoco.rollout import Rollout

from sisyphus.balance import BalancePolicy, NeuralBalancePolicy, make_policy, push_schedule
from sisyphus.humanoid import Humanoid
from sisyphus.train_balance import simulate


def test_pushes_have_requested_impulses():
    b = Humanoid()
    forces = push_schedule(b, np.random.default_rng(42), 15, 400)
    np.testing.assert_array_equal(forces, push_schedule(b, np.random.default_rng(42), 15, 400))
    assert not forces[:, 0].any()
    assert not forces[:, :, [1, 3, 4, 5]].any()
    active = np.where(np.any(forces, axis=(1, 2)))[0]
    assert len(active) == 10 and active[-1] < 325
    for push in active.reshape(2, 5):
        assert np.all(np.diff(push) == 1)
        impulse = np.linalg.norm(forces[push].sum(axis=0)) * b.dt
        assert 7.5 <= impulse <= 15


@pytest.mark.parametrize("kind", ["linear", "mlp", "rnn"])
def test_parallel_training_matches_single_body_under_force(kind):
    b = Humanoid()
    rng = np.random.default_rng(7)
    shape = (26, 10) if kind == "linear" else NeuralBalancePolicy.shape(b, kind == "rnn")
    weights = rng.normal(0, 0.1, size=(2, *shape))
    pushes = np.stack([push_schedule(b, rng, limit, 200) for limit in (0, 8)])
    with Rollout(nthread=2) as pool:
        workers = [mujoco.MjData(b.model) for _ in range(2)]
        scores, passes = simulate(b, pool, workers, weights, pushes)

    for i, w in enumerate(weights):
        for j, schedule in enumerate(pushes):
            b.reset()
            policy = make_policy(b, w)
            rewards, stable = [], []
            for forces in schedule:
                b.data.xfrc_applied[:] = forces
                b.advance(policy.action(b.observe()))
                height = b.head_height / b.standing_height
                vx, vz, omega = b.data.qvel[:3]
                rewards.append(min(height, 1) / (1 + vx**2 + vz**2 + (0.64*omega)**2))
                stable.append(height >= 0.95 and np.hypot(vx, vz) < 0.25 and abs(omega) < 0.5)
            np.testing.assert_allclose(scores[i, j], np.mean(rewards), atol=1e-4)
            assert passes[i, j] == all(stable[-50:])


def test_loading_policy_mid_episode_preserves_reference():
    body = Humanoid()
    weights = np.random.default_rng(42).normal(size=(26, 10))
    initial = BalancePolicy(body, weights)
    body.advance(np.ones(10))
    obs = body.observe()
    loaded = BalancePolicy(body, weights)
    np.testing.assert_array_equal(initial.action(obs), loaded.action(obs))


def test_only_recurrent_policy_retains_history_and_reset_clears_it():
    body = Humanoid()
    rng = np.random.default_rng(42)
    obs = body.observe()
    disturbed = obs.copy()
    disturbed[1] += 0.3
    for recurrent in (False, True):
        shape = NeuralBalancePolicy.shape(body, recurrent)
        policy = make_policy(body, rng.normal(0, 0.1, size=shape))
        first = policy.action(obs)
        np.testing.assert_allclose(first, body.standing_action, atol=1e-12)
        policy.action(disturbed)
        assert np.allclose(policy.action(obs), first) == (not recurrent)
        policy.reset()
        np.testing.assert_array_equal(policy.action(obs), first)
