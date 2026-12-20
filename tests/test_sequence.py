import numpy as np

from sisyphus.sequence import sequence_take


def test_four_distinct_recoveries_in_one_scene():
    frames, start, phases = sequence_take()
    np.testing.assert_allclose(np.diff(frames[:, 0]), .02, atol=1e-10)
    assert np.abs(np.diff(frames[:, [1, 14]], axis=0)).max() < .1
    assert (frames[:, 14] > frames[:, 1]).all()
    assert np.abs(frames[:, 3]).max() < np.pi / 2  # unwrapped pitch, no rolls
    changes = np.flatnonzero(phases[:-1] != phases[1:]) + 1
    assert list(phases[changes]) == ["slide", "catch", "rise", "push"] * 4
    slides, _, rises, pushes = changes.reshape(4, 4).T
    assert (frames[slides, 14] > start + 3.).all()
    assert len(set(pushes - rises)) == 4
    for push in pushes:
        assert frames[push + 175, 14] - frames[push, 14] > 1.
