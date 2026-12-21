import hashlib

import numpy as np
import pytest

from sisyphus.pause import WEIGHTS, run


def test_original_pause_and_failed_restart():
    assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == (
        "a9c3fc0bfd50003583dc951ee2df524b1c4662c5d367342912451f537455a04d"
    )
    row, trace = run(180, 4, film=True)
    assert row["held"] and row["final_gesture"]
    assert row["longest_s"] == pytest.approx(4.62, abs=0.04)
    assert row["stone_range_m"] < 0.001
    np.testing.assert_array_equal(
        trace["phase"], ["push"] * 200 + ["pause"] * 250 + ["restart"] * 100
    )
    frames = trace["frames"]
    np.testing.assert_allclose(np.diff(frames[:, 0]), 0.02, atol=1e-10)
    np.testing.assert_allclose(frames[[199, 449], 14], [2.2493, 2.169], atol=0.002)
    assert frames[-1, 2] < 0.3


def test_gesture_can_precede_a_fall():
    row, trace = run(180, 6)
    assert trace is None
    assert row["gesture"] and not row["final_gesture"]
    assert row["fell"] and not row["held"]


def test_missed_pause_is_not_a_negative_gesture():
    row, trace = run(183, 4, film=True)
    assert row["status"] == "early_fall"
    assert row["gesture"] == "" and trace is None
    with pytest.raises(ValueError):
        run(180, 1.01)
