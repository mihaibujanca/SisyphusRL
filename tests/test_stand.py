import numpy as np
import pytest

from sisyphus.humanoid import Humanoid
from sisyphus.stand import STARTS, StandEnv


@pytest.mark.parametrize("start", STARTS)
def test_seeded_rollout(start):
    env = StandEnv(start, seconds=0.1)
    env.action_space.seed(12)
    actions = [env.action_space.sample() for _ in range(5)]

    def rollout():
        obs, info = env.reset(seed=1)
        assert info["start"] == start
        states = [obs]
        for i, action in enumerate(actions):
            obs, reward, terminated, truncated, _ = env.step(action)
            assert env.observation_space.contains(obs)
            assert np.isfinite(obs).all()
            assert not terminated
            assert truncated == (i == 4)
            assert reward == pytest.approx(min(env.body.head_height / env.body.standing_height, 1))
            states.append(obs)
        return states

    np.testing.assert_array_equal(rollout(), rollout())


@pytest.mark.parametrize(("start", "direction"), [("front", 1), ("back", -1)])
def test_fallen_starts(start, direction):
    env = StandEnv(start)
    poses = []
    for seed in range(4):
        obs, _ = env.reset(seed=seed)
        assert direction * np.sin(env.body.data.qpos[2]) > 0.9
        assert env.body.head_height < 0.3
        poses.append(obs)
    assert not np.allclose(poses, poses[0])


def test_motor_limits_and_translation_invariance():
    body = Humanoid()
    before = body.observe()
    body.data.joint("root_x").qpos[0] += 5
    np.testing.assert_array_equal(before, body.observe())
    for sign, target in [(-1, body.low), (1, body.high)]:
        body.advance(np.full(body.model.nu, sign))
        np.testing.assert_allclose(body.data.ctrl, target, atol=1e-12)


def test_resting_pose_is_supported_by_feet():
    body = Humanoid()
    action = 2 * (body.data.ctrl - body.low) / (body.high - body.low) - 1
    for _ in range(50):
        body.advance(action)
    assert body.head_height == pytest.approx(body.standing_height, abs=0.01)
    assert {body.model.geom(c.geom2).name for c in body.data.contact} == {"foot_l", "foot_r"}


def test_stability_requires_a_full_second():
    from sisyphus.evaluate import evaluate

    class HoldPose:
        def predict(self, obs, deterministic):
            assert deterministic
            return action, None

    for seconds, expected in [(0.98, False), (1.0, True)]:
        env = StandEnv("balance", seconds=seconds)
        body = env.body
        action = 2 * (body.data.ctrl - body.low) / (body.high - body.low) - 1
        assert evaluate(env, HoldPose(), seed=1)["stable_final_second"] == expected
