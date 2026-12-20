import numpy as np

from sisyphus.cycle import simulate
from sisyphus.reversals import simulate as single_attempt


def test_continuous_return_into_a_second_climb():
    frames, start, phase = simulate(32.)
    reference, _ = single_attempt("combined", seconds=11.)
    np.testing.assert_allclose(frames[:len(reference)], reference, atol=1e-8)
    np.testing.assert_allclose(np.diff(frames[:, 0]), .02, atol=1e-10)
    # Continuous translations and unwrapped angles even at the handoff.
    assert np.abs(np.diff(frames[:, [1, 14]], axis=0)).max() < .2
    assert np.abs(np.diff(frames[:, 3])).max() < .5
    transitions = np.flatnonzero(phase[1:] != phase[:-1]) + 1
    assert list(phase[transitions[:5]]) == ["slide", "catch", "rise", "push", "slide"]
    _, _, rise, push, slide = transitions[:5]
    assert abs(frames[rise, 14] - start) < .5
    assert abs(frames[rise-1, 17]) < .45
    assert frames[push + 175, 14] > frames[push, 14] + 1.
    assert frames[push:slide, 14].max() > start + 3.
    assert (frames[:, 14] > frames[:, 1]).all()


def test_loaded_rise_braces_against_stone_and_resumes_classic():
    from mujoco.rollout import Rollout
    from sisyphus.cycle import Cycle
    from sisyphus.loaded import LoadedRise

    with Rollout(nthread=6) as pool:
        cycle = Cycle(pool, 6, seed=0, search_seed=5, search_type=LoadedRise)
        b = cycle.body
        d = b.data
        loads, pitch = [], []
        for _ in range(round(26 / b.dt)):
            cycle.step()
            if cycle.phase == "rise":
                loads.append(d.sensordata[0] + d.sensordata[3])
                pitch.append(d.qpos[2])
            elif loads and cycle.phase == "push":
                break
        assert cycle.phase == "push"
        assert 4 < len(loads)*b.dt < 6
        assert np.count_nonzero(np.array(loads) > 10)*b.dt > 1.5
        assert np.max(np.abs(pitch)) < np.pi/2
        assert b.head_height > 1.28
        handoff = d.qpos[13]
        for _ in range(round(3.5 / b.dt)):
            cycle.step()
            assert b.head_height > 1.
        assert d.qpos[13] > handoff + 1.
