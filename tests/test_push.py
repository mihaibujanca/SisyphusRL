import mujoco
from mujoco.rollout import Rollout
import numpy as np
import pytest

from sisyphus.evaluate_push import evaluate
from sisyphus.push import (ContactAudit, PushController, PushPolicy, observation, push_body,
                           reset_contact, rollout, trial, trials)
from sisyphus.train_push import direction, hand_score, score
from sisyphus.transfer import transfer_body


@pytest.mark.parametrize("shoulder,elbow", [(.6, .85), (.72, .95), (.84, 1.05)])
def test_contact_reset(shoulder, elbow):
    b = push_body()
    reset_contact(b, shoulder, elbow)
    m, d = b.model, b.data
    np.testing.assert_array_equal(m.opt.gravity, transfer_body().model.opt.gravity)
    assert m.body("ball").mass[0] == 38
    assert np.all(d.qvel == 0)
    assert np.max(np.abs(d.sensordata)) < .01
    touched = set()
    for c in d.contact:
        if m.geom("ball").id in c.geom:
            assert c.dist >= -2e-6
            touched.update(m.geom(g).name for g in c.geom)
    assert touched == {"ball", "floor", "paddle_l", "paddle_r"}


def test_inputs_are_relative_and_body_observation_is_unchanged():
    b = push_body()
    s = reset_contact(b)
    f = np.arange(6.)
    obs = observation(s, f)
    assert obs.shape == (35,)
    np.testing.assert_array_equal(obs[:26], b.observe())
    s[[1, 14]] += 10
    s[16] += 5
    np.testing.assert_allclose(observation(s, f), obs)
    s[17:19] = [1., -2.]
    s[30:] = [3., 1., -4.]
    np.testing.assert_allclose(observation(s, f)[28:], [2, 3, -4, 0, 2, 3, 5])
    assert transfer_body().model.nsensordata == 0


def test_palm_force_is_measured_on_the_ball():
    b = push_body()
    b.data.qpos[-3] -= .001
    mujoco.mj_forward(b.model, b.data)
    assert np.all(b.data.sensordata[[0, 3]] > 1)
    b.data.qpos[-3] += .2
    mujoco.mj_forward(b.model, b.data)
    np.testing.assert_array_equal(b.data.sensordata, 0.)


def test_paired_score_does_not_count_a_launch_as_joint_progress():
    b = push_body()
    s = reset_contact(b)
    end = np.tile(s, (2, 1))
    end[:, 14] += 3.
    end[1, 1] += 2.
    np.testing.assert_allclose(score(b, s, end, False), [3., 3.])
    np.testing.assert_allclose(score(b, s, end, True), [0., 2.], atol=1e-8)
    noise = np.ones((24, 3, 2))
    np.testing.assert_array_equal(direction(noise, np.ones(48), .1), 0.)


@pytest.mark.parametrize("frequency", [0., 1.65])
def test_batched_and_single_rollouts_match_with_disturbances(frequency):
    b = push_body()
    policy = PushPolicy(b, frequency)
    weights = np.random.default_rng(42).normal(0, .1, policy.shape)
    steps = 60
    initial = trials(b, [4, 5], 1., steps)
    workers = [mujoco.MjData(b.model) for _ in range(2)]
    with Rollout(nthread=2) as pool:
        result = evaluate(b, pool, workers, policy, weights, initial, steps)
        single = trial(b, np.random.default_rng(5), 1., steps)
        end, forces = list(rollout(b, pool, workers, policy, weights, single, steps))[-1]
        assert result["ball_m"][1] == pytest.approx(end[0, 14] - single[0][14])
        assert forces.shape == (1, 6)
        pair = np.stack([weights, weights])
        end_pair, _ = list(rollout(b, pool, workers, policy, pair, single, steps))[-1]
        np.testing.assert_allclose(end_pair, np.tile(end, (2, 1)))


def test_uphill_impulse_attribution_uses_physics_steps_and_excludes_floor():
    b = push_body(audit=True)
    audit = ContactAudit(b.model, 2)
    assert audit.parts[:2] == ["paddle_l", "paddle_r"]
    assert set(audit.parts) == {b.model.geom(i).name for i in range(b.model.ngeom)} - {"floor", "ball"}
    samples = np.zeros((2, 2, b.model.nsensordata))
    samples[0, :, 0] = [10., -10.]  # Only the uphill impulse counts.
    samples[0, 0, 3] = 20.
    samples[0, 1, 3 * audit.parts.index("thigh_l")] = 10.
    samples[0, :, 2] = 100.  # Normal to the slope.
    audit(samples)
    result = audit.metrics()
    np.testing.assert_allclose(result["paddle_l_ns"], [.02, 0])
    np.testing.assert_allclose(result["palm_share"], [.75, 0])
    np.testing.assert_allclose(result["both_fraction"], [.5, 0])


def test_audit_cannot_change_policy_inputs_or_motion():
    plain, measured = push_body(), push_body(audit=True)
    policy = PushPolicy(plain, 1.65)
    weights = np.random.default_rng(42).normal(0, .1, policy.shape)
    results = []
    with Rollout() as pool:
        for b in (plain, measured):
            start = trials(b, [42], 1., 70)
            results.append(evaluate(b, pool, [b.data], PushPolicy(b, 1.65), weights, start, 70))
    for key in results[0]:
        np.testing.assert_allclose(results[0][key], results[1][key])


def test_hands_only_earn_extra_credit_with_progress():
    b = push_body()
    start = reset_contact(b)
    state = np.tile(start, (4, 1))
    state[1:, [1, 14]] += .01
    forces = np.zeros((4, 6))
    forces[[0, 2, 3], 0] = 100.
    forces[[0, 3], 3] = 100.
    scores = hand_score(b, start, [(state, forces)])
    assert scores[0] == pytest.approx(0., abs=1e-8)
    assert 0 < scores[1] < scores[2] < scores[3]


def test_controller_enters_without_reset_and_advances_live_physics(tmp_path):
    b = push_body()
    p = PushPolicy(b, 1.65)
    path = tmp_path / "policy.npz"
    np.savez(path, frequency=p.frequency, weights=np.zeros(p.shape))
    b.data.time = 7.
    b.data.qvel[-3] = -.2
    actor = PushController(b, path)
    assert b.data.time == 7. and b.data.qvel[-3] == -.2
    actor.step()
    assert b.data.time == pytest.approx(7. + b.dt)
    assert actor.steps == 1
    assert actor.forces[0] > 0
    before = b.data.qpos.copy()
    actor.enter()
    np.testing.assert_array_equal(b.data.qpos, before)
    assert actor.steps == 0


def test_saved_policy_moves_the_boulder_using_both_hands():
    from pathlib import Path

    b = push_body(audit=True)
    path = Path(__file__).resolve().parents[1] / "policies" / "push_hands.npz"
    actor = PushController(b, path)
    start = b.data.qpos[13]
    impulse = np.zeros(2)
    for _ in range(200):
        actor.step()
        impulse += np.maximum(actor.forces[::3], 0) * b.dt
    assert b.data.qpos[13] > start + 1.
    assert b.head_height > .6 * b.standing_height
    assert np.all(impulse > 10.)
