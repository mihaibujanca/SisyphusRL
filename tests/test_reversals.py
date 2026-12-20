import numpy as np

from sisyphus.reversals import Attempt, CASES, simulate, summary


def test_reversals_start_in_the_same_pose_and_use_classic():
    control = Attempt("control")
    for case in CASES:
        trial = Attempt(case)
        np.testing.assert_array_equal(trial.body.data.qpos, control.body.data.qpos)
        np.testing.assert_array_equal(trial.actor.weights, control.actor.weights)
        assert trial.body.model.body("ball").mass[0] == 38.


def test_combined_preserves_the_natural_turn_before_losing_traction():
    hill, start = simulate("steeper")
    combined, _ = simulate("combined")
    peak = hill[:, 14].argmax()
    assert hill[peak, 14] - start > 3.
    np.testing.assert_allclose(combined[:peak+1], hill[:peak+1], atol=1e-8)
    assert summary(hill, start)["return_s"] is None
    assert summary(combined, start)["together"]


def test_returning_stone_can_pass_the_climber():
    frames, start = simulate("force")
    result = summary(frames, start)
    assert result["return_s"] > result["peak_s"]
    assert not result["together"]


def test_saved_modes_reproduce_classic_outcomes():
    from sisyphus.reversals import MODES

    # Peaks from the original A, B, D, G and H clips, projected onto the slope.
    expected = {"normal": 6.81, "fatigue": 3.96, "divine": 4.00, "slip": 4.35, "combined": 3.62}
    assert MODES.keys() == expected.keys()
    for mode, peak in expected.items():
        frames, start = simulate(mode)
        assert len(frames) == 620
        result = summary(frames, start)
        np.testing.assert_allclose(result["peak_m"], peak, atol=.02)
        assert result["together"] == (mode in ("slip", "combined"))
        assert (result["return_s"] is not None) == (mode in ("divine", "slip", "combined"))
