import json

import numpy as np
import pytest
from mujoco.rollout import Rollout

from sisyphus.choice import Motion, Preference
from sisyphus.cycle import Cycle
from sisyphus.evaluate_falls import Trial, restore, snapshot


def test_preference_and_exploration_are_separate():
    motions = [
        Motion("roll", 2, 2),
        Motion("direct", 4, 1),
        Motion("roll", 5, 0.5),
    ]
    rng = np.random.default_rng(42)
    for name, best in (("quick", 0), ("direct", 1), ("compact", 2), ("roll", 2)):
        assert Preference(name).choose(motions, rng) == (best, best)
        preferred, other = Preference(name, explore=1).choose(motions, rng)
        assert preferred == best and other != best
    assert Preference("direct", explore=1).choose(motions[:1], rng) == (0, 0)
    # A range of draws tests the intermediate probability without a statistical tolerance.
    for seed in range(10):
        expected = np.random.default_rng(seed).random() < 0.3
        best, choice = Preference("quick", explore=0.3).choose(motions, np.random.default_rng(seed))
        assert (choice != best) == expected


def test_bad_options_are_rejected():
    with pytest.raises(ValueError):
        Preference("unknown")
    for args in (
        dict(attempts=0),
        dict(seed=-1),
        dict(explore=-0.1),
        dict(explore=1.1),
        dict(explore=np.nan),
    ):
        with pytest.raises(ValueError):
            Preference("roll", **args)


def test_no_passing_proposals_never_forces_a_choice(tmp_path):
    with Rollout(nthread=1) as pool:
        trial = Trial(pool, 1, 100, tmp_path, free=True, preference=Preference("direct"))
        trial.search.find = lambda *a, **kw: None
        (row,) = trial.run(1)
        assert row["outcome"] == "no_plan" and json.loads(row["options"]) == []
        assert row["motion"] == row["selected"] == ""


def test_same_landing_same_candidates_different_rise(tmp_path):
    with Rollout(nthread=5) as pool:
        rows, traces = [], []
        for explore in (0, 1):
            folder = tmp_path / str(explore)
            folder.mkdir()
            trial = Trial(
                pool,
                5,
                100,
                folder,
                free=True,
                mass=50,
                handoff="hold",
                preference=Preference("direct", explore=explore, attempts=2),
            )
            (row,) = trial.run(1)
            rows.append(row)
            assert row["steep"] and row["explored"] == explore
            with np.load(folder / "100.npz") as trace:
                traces.append(trace["frames"])
            with np.load(folder / "100-1.npz") as saved:
                branch = Cycle(pool, 5, seed=100, mass=50, preference=trial.preference)
                restore(branch, saved)
                assert snapshot(branch)["choice_rng"] == str(saved["choice_rng"])
        assert [row["motion"] for row in rows] == ["direct", "roll"]
        assert rows[0]["options"] == rows[1]["options"]
        assert rows[0]["preferred"] == rows[1]["preferred"]
        start = round(rows[0]["time_s"] / trial.body.dt)
        np.testing.assert_array_equal(traces[0][:start], traces[1][:start])
        for trace, row in zip(traces, rows):
            rise = trace[start : start + round(row["rise_s"] / trial.body.dt)]
            assert (rise[:, 3].min() < -np.pi) == (row["motion"] == "roll")
            assert row["retreat_m"] == pytest.approx(
                trace[start - 1, 1] - rise[:, 1].min(), abs=0.001
            )
