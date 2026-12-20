import numpy as np
import pytest

from sisyphus.balance import make_policy
from sisyphus.evaluate_feedback import disturbance, paired
from sisyphus.rise import SETTLE_STEPS, RiseFeedback, RisePolicy, demonstration_spread
from sisyphus.stand import StandEnv
from sisyphus.train_feedback import gains


def test_tracking_corrects_pitch_across_roll_and_limits_motors(tmp_path):
    path = tmp_path / "front.npz"
    reference = np.zeros((1, 1, 25))
    reference[0, 0, 1] = -2*np.pi
    matrix = np.zeros((1, 1, 25, 10))
    matrix[0, 0, 1, 0] = -2
    np.savez(path, actions=np.zeros((1, 10)), reference=reference, gains=matrix)
    policy = RiseFeedback(path)
    obs = np.zeros(26)
    obs[2] = 1
    np.testing.assert_array_equal(policy.action(obs, 0), np.zeros(10))
    for pitch in (0.1, -0.1, 1.0):
        obs[1:3] = np.sin(pitch), np.cos(pitch)
        assert policy.action(obs, 0)[0] == pytest.approx(np.clip(-2*pitch, -1, 1))


def test_spread_excludes_self_and_is_phase_specific():
    ref = np.zeros((2, 2, 25))
    ref[1, 0, 0] = 0.2
    ref[1, 1, 12] = 0.5
    np.testing.assert_allclose(demonstration_spread(ref), [0.04, 0.0025])


def test_lqr_corrects_controllable_axis():
    b = np.zeros((25, 10))
    b[0, 0] = 1
    k = gains([(np.eye(25), b)])[0]
    assert -1 < k[0, 0] < -0.99
    assert np.count_nonzero(k) == 1


def test_same_motion_and_impulse_match_when_feedback_zero(tmp_path):
    env = StandEnv("front")
    env.reset(seed=12)
    body = env.body
    balancer = make_policy(body, np.zeros((26, 10)))
    plan = np.tile(body.standing_action, (SETTLE_STEPS+10, 1))
    path = tmp_path / "landing.npz"
    np.savez(path, plan=plan, obs=body.observe()[None], entries=[], labels=[0])
    policy = RisePolicy(path)
    path = tmp_path / "feedback.npz"
    np.savez(path, actions=plan[SETTLE_STEPS:], reference=np.zeros((1, 10, 25)),
             gains=np.zeros((1, 10, 25, 10)))
    tracker = RiseFeedback(path)
    t0 = body.data.time
    rows = list(paired(body, balancer, policy, tracker, 513, [8]))
    assert [r.pop("mode") for r in rows] == ["original", "replay", "feedback"]
    assert rows[0] == rows[1] == rows[2]
    assert abs(rows[0]["signed_Ns"]) == 8
    start, duration, _ = disturbance(513, 10, body.dt)
    assert 0 <= start <= 10 - duration
    assert body.data.time == pytest.approx(t0 + len(plan)*body.dt + 4)
    assert not body.data.xfrc_applied.any()
