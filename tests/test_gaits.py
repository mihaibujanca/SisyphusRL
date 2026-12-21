import numpy as np
from mujoco.rollout import Rollout

from sisyphus.evaluate_climb import climb
from sisyphus.evaluate_gaits import GaitTrial


def test_reaching_the_steep_section_is_distinct_from_reaching_the_summit():
    assert climb(180, 50, 9, gait="stoic")["outcome"] == "steep"
    assert climb(180, 50, 9, gait="stoic", summit=True)["outcome"] == "rollback"
    assert climb(180, 50, 9, gait="low", summit=True)["outcome"] == "summit"


def test_midstride_switch_preserves_clock_and_depends_on_timing():
    assert climb(180, 50, 9, switch=(3.8, "stoic"))["outcome"] == "steep"
    assert climb(180, 50, 9, switch=(4.0, "stoic"))["outcome"] == "fall"


def test_gait_choice_changes_preview_but_preserves_the_landing(tmp_path):
    with Rollout(nthread=4) as pool:
        for late in (False, True):
            folder = tmp_path / str(late)
            folder.mkdir()
            trial = GaitTrial(pool, 4, 180, folder, ["stoic"], late)
            (row,) = trial.attempts()
            assert row["gait"] == "stoic"
            assert row["preview"] == ("classic" if late else "stoic")
            with np.load(folder / "180-1.npz") as landing:
                if not late:
                    state = landing["state"]
                    assert row["outcome"] == "steep"
                else:
                    np.testing.assert_array_equal(landing["state"], state)
                    assert row["outcome"] == "fell"
