import json

import numpy as np
import pytest
from mujoco.rollout import Rollout

from sisyphus import expression
from sisyphus.motor_search import Sampling


def test_intensity_measures_velocity_changes_even_at_fixed_duration():
    time = np.arange(60) * 0.02
    constant = np.tile(time[:, None], (1, 10))
    assert expression.intensity(constant, 0.02) == pytest.approx(0)
    pulse = np.sin(6 * time[:, None])
    score = expression.intensity(pulse, 0.02)
    assert score > 0
    assert expression.intensity(2 * pulse + constant, 0.02) == pytest.approx(2 * score)


def test_comparison_requires_shared_contrast_and_similar_push_time():
    def row(rise, push, seconds=6, outcome="ok"):
        return dict(rise_intensity=rise, push_intensity=push, push_s=seconds, outcome=outcome)

    rows = [row(1, 2), row(8, 1), row(10, 12, 8), row(7, 9, outcome="fell")]
    assert expression.contrast(rows) is None
    assert expression.contrast([*rows, row(2, 4, 6.3)]) == (0, 4)
    with pytest.raises(ValueError):
        Sampling(4, 5, 0.5)


def test_same_landing_same_hill_two_expressions(tmp_path, monkeypatch):
    monkeypatch.setattr(expression, "RISES", (expression.RISES[0], expression.RISES[3]))
    monkeypatch.setattr(expression, "PUSHES", (expression.PUSHES[2], expression.PUSHES[5]))
    folder = tmp_path / "pair"
    with Rollout(nthread=4) as pool:
        a, b = expression.compare(folder, 101, 4, pool)
    assert all(r["both"] >= 0.7 for r in (a, b))
    for k in ("rise_intensity", "push_intensity"):
        assert b[k] > a[k]
    report = json.loads((folder / "comparison.json").read_text())
    assert len(report["trials"]) == 4
    with np.load(folder / "101.npz") as opening:
        start = opening["frames"]
    for name in ("restrained", "frantic"):
        with np.load(folder / f"{name}.npz") as trace:
            frames = trace["frames"]
            np.testing.assert_array_equal(frames[: len(start)], start)
            np.testing.assert_allclose(np.diff(frames[:, 0]), 0.02, atol=1e-10)
            assert trace["phase"][len(start)] == "rise"
            assert frames[-1, 14] >= expression.STEEP_START
