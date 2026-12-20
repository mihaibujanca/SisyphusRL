import numpy as np
import pytest

from sisyphus.balance import make_policy
from sisyphus.evaluate_reactive import recover
from sisyphus.humanoid import Humanoid
from sisyphus.reactive import ReactiveRise
from sisyphus.train_reactive import affine_heads, features, gate_weights


def test_gate_matches_scaled_observation_distance():
    rng = np.random.default_rng(42)
    obs = rng.normal(size=(8, 26))
    centers = rng.normal(size=(16, 26))
    nearest = np.linalg.norm(features(obs[:, None] - centers), axis=-1).argmin(axis=1)
    scores = np.c_[obs, np.ones(len(obs))] @ gate_weights(centers).T
    np.testing.assert_array_equal(scores.argmax(axis=1), nearest)


def test_local_controller_preserves_nominal_targets_and_roll_derivative():
    rng = np.random.default_rng(1)
    states = rng.normal(size=(4, 25))
    states[0, 1] = -2*np.pi
    gains = rng.normal(size=(4, 25, 10))
    target = rng.uniform(-1, 1, 10)
    obs, heads = affine_heads(states, gains, target)

    def actions(x):
        return np.einsum("ni,nij->nj", np.c_[x, np.ones(len(x))], heads)

    np.testing.assert_allclose(actions(obs), np.tile(target, (4, 1)), atol=1e-10)
    eps = 1e-3
    moved = obs.copy()
    moved[:, 1] = np.sin(states[:, 1]+eps)
    moved[:, 2] = np.cos(states[:, 1]+eps)
    np.testing.assert_allclose((actions(moved)-actions(obs))/eps, gains[:, 1], atol=2e-4)


def test_action_has_no_clock_or_required_predecessor(tmp_path):
    centers = np.eye(3, 26)
    motors = np.zeros((2, 27, 10))
    motors[:, -1] = [[2.0], [-0.3]]
    path = tmp_path / "policy.npz"
    np.savez(path, gate=gate_weights(centers), head=[1, -1, 0], motors=motors)
    policy = ReactiveRise(path)
    for i in [2, 1, 0, 0, 2, 0]:
        command = policy.action(centers[i])
        if i == 1:
            assert command is None
        else:
            np.testing.assert_allclose(command, -0.3 if i == 0 else 1.0)


def test_timeout_counts_as_failure_and_clears_force():
    b = Humanoid()
    bal = make_policy(b, np.zeros((26, 10)))
    row = recover(b, bal, lambda obs: b.standing_action, impulse=8, budget=0.04)
    assert row["handoff_s"] is None
    assert not row["recovered"]
    assert b.data.time == pytest.approx(0.04)
    assert not b.data.xfrc_applied.any()
