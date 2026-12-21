import numpy as np
import pytest

from sisyphus.pause import run
from sisyphus.resume import choose
from sisyphus.reversals import STEEP_START
from sisyphus.train_resume import paused


def test_original_pause_is_unchanged_before_resuming_classic():
    baseline, old = run(180, 4, film=True)
    row, trace = run(180, 4, film=True, resume_classic=True)
    assert all(row[k] == v for k, v in baseline.items())
    for key in ("frames", "phase"):
        np.testing.assert_array_equal(trace[key][:450], old[key][:450])
    assert row["outcome"] == "steep"
    assert row["direct_outcome"] == "fall"
    np.testing.assert_array_equal(trace["phase"][450:500], ["transition"] * 50)
    assert (trace["phase"][500:] == "classic").all()
    frames = trace["frames"]
    np.testing.assert_allclose(np.diff(frames[:, 0]), 0.02, atol=1e-10)
    assert frames[-1, 14] >= STEEP_START
    assert row["progress_m"] == pytest.approx(frames[-1, 14] - frames[499, 14])
    assert row["classic_s"] > 4 and row["progress_m"] > 1.5 and row["both"] > 0.8


def test_preview_preserves_live_state_and_contacts():
    a = paused(180, 8)
    d = a.body.data

    def snapshot():
        return np.r_[
            d.time,
            d.qpos,
            d.qvel,
            d.ctrl,
            d.qacc_warmstart,
            a.body.model.geom_friction.ravel(),
            a.peak,
            a.actor.steps,
            a.actor.forces,
        ]

    before = snapshot()
    name, _, steps = choose(a)
    assert name == "short" and steps == 20
    np.testing.assert_array_equal(snapshot(), before)


@pytest.mark.parametrize(
    "seed,at,outcome",
    [(183, 4, "missed_pause"), (180, 6, "fell_during_pause"), (257, 2, "no_plan")],
)
def test_unsuccessful_resume_is_reported_without_forcing_motion(seed, at, outcome):
    row, trace = run(seed, at, film=True, resume_classic=True)
    assert row["outcome"] == outcome and row["classic_s"] == ""
    if trace is not None:
        assert set(trace["phase"]) == {"push", "pause"}
