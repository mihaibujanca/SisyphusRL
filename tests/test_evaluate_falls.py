import mujoco
import numpy as np
import pytest
from mujoco.rollout import Rollout

from sisyphus.cycle import Cycle
from sisyphus.evaluate_falls import Trial, restore, snapshot
from sisyphus.loaded import LoadedRise


def test_failed_search_preserves_landing_and_counts_as_failure(tmp_path):
    with Rollout(nthread=1) as pool:
        trial = Trial(pool, 1, 100, tmp_path)
        trial.search.try_guides = lambda only: {"test": None}
        trial.search.screened = trial.search.verified = 0
        (row,) = trial.run(1)
        assert row["side"] == "back"
        assert row["outcome"] == "no_plan"
        assert row["recovery_requested"] == 1
        assert row["push"] == row["upright"] == 0
        with np.load(tmp_path / "100.npz") as trace:
            assert len(trace["frames"]) == round(row["time_s"] / trial.body.dt)
            assert trace["phase"][-1] == "catch"

        restored = Trial(pool, 1, 0, tmp_path)
        with np.load(tmp_path / "100-1.npz") as saved:
            restore(restored, saved)
            for field, value in snapshot(restored).items():
                np.testing.assert_array_equal(value, saved[field])
        # Returning to the search decision should consume no extra simulation time.
        for cycle in (trial, restored):
            cycle.plan_recovery = lambda: np.zeros((2, cycle.body.model.nu))
        trial.phase, trial.plan, trial.index = "rise", trial.plan_recovery(), 0
        for _ in range(10):
            trial.step()
            restored.step()
            np.testing.assert_array_equal(trial.body.data.qpos, restored.body.data.qpos)
            np.testing.assert_array_equal(trial.body.data.qvel, restored.body.data.qvel)


def test_native_cadence_reaches_second_landing_without_selecting_falls(tmp_path):
    with Rollout(nthread=6) as pool:
        trial = Trial(pool, 6, 0, tmp_path)
        first, second = trial.run(2)
        assert first["side"] == "front"
        assert first["guide"] == "loaded"
        assert first["upright"] and first["push"]
        assert first["progress_m"] >= 1
        assert second["side"] == "back"
        assert second["outcome"] == "no_plan"
        assert not any(second[name] for name in ("loaded", "quick", "kneeling", "brace"))


@pytest.mark.parametrize("seed, mass", [(118, 50), (249, 38)])
def test_early_fall_rejoins_without_rollback_or_grip_change(tmp_path, seed, mass):
    with Rollout(nthread=4) as pool:
        trial = Trial(pool, 4, seed, tmp_path, free=True, mass=mass, handoff="hold")
        (row,) = trial.run(1)
        assert row["trigger"] == "fall" and row["time_s"] < 5
        assert row["up"] and row["push"] and row["steep"]
        with np.load(tmp_path / f"{seed}-1.npz") as saved:
            assert saved["peak"] == 0
            np.testing.assert_array_equal(saved["friction"][:, 0], trial.grip)
            branch = Trial(pool, 4, seed, tmp_path, free=True, mass=mass, handoff="hold")
            restore(branch, saved)
        assert branch.trigger == "fall"
        branch.plan_recovery = lambda: np.zeros((2, branch.body.model.nu))
        branch.step()
        assert branch.phase == "rise"
        assert branch.body.data.time == pytest.approx(row["time_s"] + branch.body.dt)


def test_failed_return_counts_separately_from_a_second_attempt(tmp_path):
    with Rollout(nthread=4) as pool:
        trial = Trial(pool, 4, 138, tmp_path, free=True, mass=50, handoff="hold")
        first, retry = trial.run(2)
        assert first["trigger"] == "rollback" and first["outcome"] == "fell"
        assert not first["steep"]
        assert retry["trigger"] == "fall" and retry["outcome"] == "steep"
        assert retry["time_s"] > first["time_s"] + first["rise_s"] + first["fell_s"]


def test_guides_ignore_completed_turns_without_wrapping_live_pose(tmp_path):
    with Rollout(nthread=4) as pool:
        Trial(pool, 4, 0, tmp_path, screen=True).run(1)
        for turns in (0, -1, 1):
            trial = Cycle(pool, 4, seed=0, search_type=LoadedRise)
            with np.load(tmp_path / "0-1.npz") as saved:
                restore(trial, saved)
            b = trial.body
            b.data.qpos[2] += turns * 2 * np.pi
            mujoco.mj_forward(b.model, b.data)
            before = snapshot(trial)["state"]
            search = trial.search
            plans = (
                search.find(np.random.default_rng(5)),
                search.from_example(*search.variations[-1]),
            )
            assert all(plan is not None for plan in plans)
            np.testing.assert_array_equal(snapshot(trial)["state"], before)
            if turns == 0:
                reference = plans
            else:
                for plan, expected in zip(plans, reference):
                    np.testing.assert_array_equal(plan, expected)


def test_timeout_before_landing_is_not_a_search_failure(tmp_path):
    with Rollout(nthread=1) as pool:
        trial = Trial(pool, 1, 249, tmp_path, screen=True)
        (row,) = trial.run(1, seconds=2.3)
        assert row["side"] == "back"
        assert row["outcome"] == "timeout_push"
        assert row["search_s"] == "" and row["verified"] == ""
        assert row["recovery_requested"] == 0
        branch = Trial(pool, 1, 249, tmp_path)
        before = snapshot(branch)["state"]
        for filename in ("249-timeout.npz", "249.npz"):
            with np.load(tmp_path / filename) as saved:
                with pytest.raises(ValueError, match="landing snapshot"):
                    restore(branch, saved)
            np.testing.assert_array_equal(snapshot(branch)["state"], before)
            assert branch.phase == "push"


def test_mass_changes_inertia_and_landing_without_changing_policy(tmp_path):
    with Rollout(nthread=1) as pool:
        light = Trial(pool, 1, 0, tmp_path, screen=True)
        heavy = Trial(pool, 1, 0, tmp_path, screen=True, mass=50.0)
        np.testing.assert_array_equal(light.body.data.qpos, heavy.body.data.qpos)
        np.testing.assert_array_equal(light.attempt.actor.weights, heavy.attempt.actor.weights)
        assert light.attempt.actor.policy.frequency == heavy.attempt.actor.policy.frequency
        ball = heavy.body.model.body("ball")
        assert ball.mass[0] == 50.0
        np.testing.assert_allclose(ball.inertia, 0.4 * 50 * 0.75**2)
        assert heavy.search.preview.model is heavy.body.model

        (row,) = heavy.run(1)
        assert row["mass"] == 50.0 and row["side"] == "back"
        with np.load(tmp_path / "0.npz") as trace:
            assert trace["mass"] == 50.0
        with np.load(tmp_path / "0-1.npz") as saved:
            with pytest.raises(ValueError, match="mass"):
                restore(light, saved)
            restore(heavy, saved)
            np.testing.assert_array_equal(snapshot(heavy)["state"], saved["state"])
        # Old snapshots without a mass field came from the original 38 kg scene.
        original = snapshot(light)
        del original["kind"]
        del original["mass"]
        restore(light, original)
        with pytest.raises(ValueError, match="mass"):
            restore(heavy, original)


def test_speed_free_handoff_keeps_slow_progress_and_standing_separate(tmp_path):
    with Rollout(nthread=4) as pool:
        trials = {}
        for mode in ("stand", "hold"):
            folder = tmp_path / mode
            folder.mkdir()
            trial = Trial(pool, 4, 100, folder, free=True, mass=50.0, handoff=mode)
            (row,) = trial.run(1)
            assert row["up"] == row["upright"] == 1
            assert row["old_push"] == 0
            assert row["progress_m"] < 1.0
            trials[mode] = row
        # The comparison changes only the preview after the common landing.
        with np.load(tmp_path / "stand/100-1.npz") as a, np.load(tmp_path / "hold/100-1.npz") as b:
            for field in a.files:
                np.testing.assert_array_equal(a[field], b[field])
        assert trials["stand"]["end"] == "fell"
        assert trials["stand"]["push"] == 0
        assert trials["hold"]["end"] == "steep"
        assert trials["hold"]["push"] == 1
        assert 3.5 < trials["hold"]["metre_s"] < trials["hold"]["steep_s"]


def test_recovering_lost_ground_counts_even_after_an_initial_retreat(tmp_path):
    with Rollout(nthread=4) as pool:
        trial = Trial(pool, 4, 103, tmp_path, free=True, mass=50.0, handoff="hold")
        (row,) = trial.run(1)
        assert row["up"] and row["progress_m"] < 0
        assert not row["sustained"] and not row["old_push"]
        assert row["push"] and row["steep"]
        assert 8.0 < row["metre_s"] < row["steep_s"]


def test_interrupted_observation_keeps_the_rise_without_claiming_a_push(tmp_path):
    with Rollout(nthread=4) as pool:
        trial = Trial(pool, 4, 100, tmp_path, free=True, mass=50.0, handoff="stand")
        (row,) = trial.run(1, seconds=21.5)
        assert row["end"] == row["outcome"] == "timeout"
        assert row["up"] == 1
        assert row["push"] == row["steep"] == 0
        assert row["old_push"] == row["metre_s"] == ""


def test_slope_rotates_gravity_and_keeps_start_and_policy_fixed(tmp_path):
    with Rollout(nthread=1) as pool:
        base = Trial(pool, 1, 100, tmp_path, mass=50.0, screen=True)
        hill = Trial(pool, 1, 100, tmp_path, mass=50.0, slope=9.25, screen=True)
        np.testing.assert_array_equal(base.body.data.qpos, hill.body.data.qpos)
        np.testing.assert_array_equal(base.attempt.actor.weights, hill.attempt.actor.weights)
        np.testing.assert_array_equal(hill.attempt.actor.forces, hill.body.data.sensordata[:6])
        for field in ("center", "rest", "frequency"):
            np.testing.assert_array_equal(
                getattr(base.attempt.actor.policy, field), getattr(hill.attempt.actor.policy, field)
            )
        g, h = [trial.body.model.opt.gravity for trial in (base, hill)]
        assert np.linalg.norm(g) == pytest.approx(np.linalg.norm(h))
        assert np.degrees(np.arctan2(-h[0], -h[2]) - np.arctan2(-g[0], -g[2])) == pytest.approx(
            0.25
        )
        assert hill.body.model.geom("summit").quat[2] == pytest.approx(np.sin(np.radians(9.25) / 2))
        (row,) = hill.run(1)
        assert row["slope"] == 9.25 and row["outcome"] == "landing_only"
        with np.load(tmp_path / "100.npz") as trace:
            assert trace["slope"] == 9.25
        with np.load(tmp_path / "100-1.npz") as saved:
            with pytest.raises(ValueError, match="slope"):
                restore(base, saved)
            restore(hill, saved)
        old = snapshot(base)
        del old["slope"]
        restore(base, old)
        with pytest.raises(ValueError, match="slope"):
            Trial(pool, 1, 100, tmp_path, slope=np.nan)


def test_branch_replays_the_same_second_recovery_from_live_state(tmp_path):
    # A later landing must also restore the advanced planner RNG, not just MuJoCo.
    with Rollout(nthread=4) as pool:
        options = dict(mass=38.0, slope=11.0, handoff="hold")
        trial = Trial(pool, 4, 100, tmp_path, free=True, **options)
        first, second = trial.run(2)
        assert first["steep"] and second["steep"]
        branch = Cycle(pool, 4, seed=100, **options)
        with np.load(tmp_path / "100-2.npz") as landing:
            restore(branch, landing)
        with np.load(tmp_path / "100.npz") as trace:
            assert trace["handoff"] == "hold" and trace["free"]
            frames = trace["frames"]
        index = round(second["time_s"] / branch.body.dt)
        for expected in frames[index:]:
            branch.step()
            d = branch.body.data
            np.testing.assert_array_equal(np.r_[d.time, d.qpos, d.qvel], expected)


def test_batch_records_options_and_does_not_overwrite(tmp_path):
    import json

    from sisyphus.evaluate_falls import run_batch

    folder = tmp_path / "test"
    run_batch(folder, [100], free=True, mass=50.0, handoff="hold", threads=1, seconds=0.1)
    config = json.loads((folder / "config.json").read_text())
    assert config["seeds"] == [100] and config["handoff"] == "hold"
    assert config["mass"] == 50 and config["free"]
    with pytest.raises(FileExistsError):
        run_batch(folder, **config)


def test_forced_guide_does_not_fall_through_and_search_seed_only_changes_planning(tmp_path):
    with Rollout(nthread=1) as pool:
        guided = Trial(pool, 1, 100, tmp_path, guide="brace")
        guided.search.from_example = lambda name, *args: None
        (row,) = guided.run(1)
        assert row["outcome"] == "no_plan" and row["brace"] == 0
        assert row["loaded"] == row["quick"] == row["kneeling"] == ""
        a = Trial(pool, 1, 100, tmp_path, free=True)
        b = Trial(pool, 1, 100, tmp_path, free=True, search_seed=11)
        for _ in range(50):
            a.step()
            b.step()
        np.testing.assert_array_equal(snapshot(a)["state"], snapshot(b)["state"])
        assert snapshot(a)["rng"] != snapshot(b)["rng"]
