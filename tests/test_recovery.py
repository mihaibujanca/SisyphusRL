import mujoco
from mujoco.rollout import Rollout
import numpy as np
import pytest

from sisyphus.balance import make_policy
from sisyphus.humanoid import Humanoid
from sisyphus.recovery import Posture, RecoveryLoop, RecoverySearch, upright
from sisyphus.stand import StandEnv
from sisyphus.transfer import place, transfer_body


def test_repeated_falls_need_new_grounded_stands():
    b = Humanoid()
    b.advance(b.standing_action)
    assert upright(b)
    env = StandEnv("back")
    env.reset(seed=10)
    down = env.body
    pose = Posture(b.dt)
    for _ in range(3):
        assert [pose.update(down) for _ in range(5)] == [None]*4 + ["down"]
        assert pose.update(down) is None
        assert all(pose.update(b) is None for _ in range(14))
        assert pose.update(down) is None
        assert [pose.update(b) for _ in range(15)] == [None]*14 + ["up"]
        assert pose.update(b) is None


def test_airborne_is_not_upright():
    b = Humanoid()
    b.data.qpos[1] += 0.1
    mujoco.mj_forward(b.model, b.data)
    assert b.head_height > b.standing_height
    assert not upright(b)


def test_preview_preserves_live_object_and_body_state():
    env = StandEnv("front")
    env.reset(seed=17)
    b = transfer_body()
    place(b, env.body.data, 0.1)
    bal = make_policy(b, np.zeros((26, 10)))
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    before = np.empty(mujoco.mj_stateSize(b.model, spec))
    mujoco.mj_getState(b.model, b.data, before, spec)
    with Rollout(nthread=1) as pool:
        search = RecoverySearch(b, bal, pool, 1)
        search.check(plan=np.tile(b.standing_action, (20, 1)))
        assert search.preview.data.time > b.data.time
        assert search.preview.data.qpos[-3] != b.data.qpos[-3]
    after = np.empty_like(before)
    mujoco.mj_getState(b.model, b.data, after, spec)
    np.testing.assert_array_equal(before, after)


def test_unexpected_disturbance_discards_plan():
    env = StandEnv("front")
    env.reset(seed=18)
    b = env.body
    bal = make_policy(b, np.zeros((26, 10)))

    class MockSearch:
        def check(self, actor):
            return None

        def find(self, rng):
            return np.tile(b.standing_action, (5, 1)), [b.observe()]*5

    loop = RecoveryLoop(b, {"front": None, "back": None}, bal, search=MockSearch())
    t0 = b.data.time
    for _ in range(5):
        loop.step()
    assert loop.searches == 1
    b.data.qvel[0] += 3
    loop.step()
    assert loop.searches == 2
    assert b.data.time == pytest.approx(t0 + 6*b.dt)
