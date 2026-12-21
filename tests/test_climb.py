import pytest

from sisyphus.evaluate_climb import climb


def test_downhill_pull_changes_the_climb_without_changing_inertia():
    light = climb(100, 38.0, 10.0)
    heavy = climb(100, 50.0, 10.0)
    loaded = climb(100, 38.0, 10.0, pull_mass=50.0)
    helped = climb(100, 50.0, 10.0, pull_mass=38.0)
    assert light["outcome"] == helped["outcome"] == "steep"
    assert heavy["outcome"] == loaded["outcome"] == "fall"
    assert light["force_N"] == heavy["force_N"] == 0.0
    assert helped["force_N"] == -loaded["force_N"] == pytest.approx(20.45, abs=0.01)
    assert loaded["mass"] == light["mass"] and helped["mass"] == heavy["mass"]
