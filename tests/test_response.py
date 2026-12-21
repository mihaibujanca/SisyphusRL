import numpy as np
from mujoco.rollout import Rollout

from sisyphus.cycle import Cycle
from sisyphus.push import observation
from sisyphus.response import StrideResponse, configure


def test_response_tracks_stone_speed_and_preserves_checkpoint():
    with Rollout(nthread=1) as pool:
        cycle = Cycle(pool, 1, seed=136, mass=50)
        actor = cycle.attempt.actor
        original = actor.policy
        saved = actor.weights.copy()
        d = cycle.body.data
        obs = []
        for vx in (0.25, -0.5, -2.0):
            state = np.r_[d.time, d.qpos, d.qvel]
            state[17] = -0.75
            state[30] = vx
            obs.append(observation(state, actor.forces))
        obs = np.stack(obs)
        configure(cycle, "classic", 2)
        expected = []
        for reading, scale in zip(obs, [1.0, 1.5, 3.0]):
            weights = saved.copy()
            weights[-2:] *= scale
            expected.append(original.action(weights, reading, 0.2))
        preview = cycle.search.push
        np.testing.assert_allclose(preview.policy.action(preview.weights, obs, 0.2), expected)
        for reading, target in zip(obs, expected):
            np.testing.assert_allclose(actor.policy.action(actor.weights, reading, 0.2), target)
        np.testing.assert_array_equal(actor.weights, saved)
        np.testing.assert_array_equal(preview.weights, saved)


def test_zero_gain_preserves_classic_on_the_way_down():
    with Rollout(nthread=1) as pool:
        cycle = Cycle(pool, 1, seed=136, mass=50)
        actor = cycle.attempt.actor
        baseline = actor.policy
        off = StrideResponse(baseline, 0)
        obs = cycle.body.contact_obs.copy()
        obs[28] = -1.0
        np.testing.assert_array_equal(
            off.action(actor.weights, obs, 0.3), baseline.action(actor.weights, obs, 0.3)
        )
