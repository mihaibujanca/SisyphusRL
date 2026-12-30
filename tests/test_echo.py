"""Timing contracts for the optional two-wave experiment."""

import numpy as np
import pytest
from mujoco.rollout import Rollout
from sisyphus.lif.echo import Response, advance, expand, KNOTS, FAST, LAG, HISTORY
from sisyphus.lif.train_echo import responses
from sisyphus.lif.world import World, STRIDE


def coefficients():
    return np.random.default_rng(42).normal(size=(KNOTS, 2, 5))


def test_echo_arrives_only_after_local_fast_wave(tmp_path):
    with Rollout(nthread=2) as pool:
        w = World(pool, 2, n=2, stagger=0, strength=FAST, delay=0.3)
        w.network.set_echo(0.46 / FAST, LAG)
        w.network.emit(0, 0, 100.0)
        p = Response(expand(coefficients()), 0.16, 0.46)
        for k in range(4):
            rows = advance(w, p)
            assert not any(rows[1]["action"])
        assert rows[1]["incoming"] == 3
        assert w.sites[1].sensed == 3
        rows = advance(w, p)
        assert any(rows[1]["action"])
        assert not any(rows[0]["action"])
        w.save(tmp_path / "state.json")
        other = World.load(tmp_path / "state.json", pool)
        assert w.network.echo == other.network.echo
        while w.tick <= 15 + LAG:
            rows = advance(w, p)
            assert rows == advance(other, p)
        assert rows[1]["incoming"] == pytest.approx(46.0)


@pytest.mark.parametrize("mask", [True, False])
def test_batched_response_matches_online_controller(mask):
    weights = coefficients()
    policy = Response(expand(weights), 0.16, 0.46)
    impulse = np.array([85.0, 110.0])
    result = responses(weights[None], impulse, 0.46, 205, mask)
    for i, mag in enumerate(impulse):
        memory = []
        for t in range(41):
            signal = {1: FAST * mag, 1 + LAG // STRIDE: 0.46 * mag}.get(t, 0.0)
            if mask and abs(signal) < 8:
                signal = 0.0
            action = policy.action(signal, memory)
            np.testing.assert_allclose(result[t, i], action.repeat(2), atol=1e-14)
            assert len(memory) <= HISTORY


def test_mask_keeps_shock_in_physics():
    with Rollout(nthread=2) as pool:
        w = World(pool, 2, n=2, stagger=0, strength=FAST)
        w.intervene("shock", 0, amplitude=3)
        p = Response(expand(coefficients()), 0.16, 0.46)
        rows = advance(w, p, mask_small=True)
        assert rows[0]["incoming"] == 3
        assert w.sites[0].sensed == 3
        assert not any(advance(w, p, mask_small=True)[0]["action"])
        with pytest.raises(ValueError):
            w.step(offset_scale=-1.0)


def test_echo_summary_uses_paired_starts_and_counts_skips():
    from sisyphus.lif.evaluate_echo import ARMS, summarize

    rows = [{"seed": 0, "skip": "landed in prelude"}]
    for i, x in enumerate([1.0, -0.5], start=1):
        outcomes = {a: {"dx": 0.0} for a in ARMS}
        outcomes["intact"]["dx"] = x
        outcomes["masked"]["dx"] = -0.5
        outcomes["omitted"]["dx"] = 0.25
        rows.append({"seed": i, "skip": None, "results": outcomes})
    report = summarize(rows)
    assert report["n"] == 2
    assert report["skips"] == {0: "landed in prelude"}
    assert report["stats"]["vs_late"]["positive"] == 1
    assert report["stats"]["interaction"]["mean"] == 0.5


def test_mask_one_delivery_keeps_physics_and_main_reading():
    from sisyphus.lif.collect_echo import leading
    from sisyphus.lif.probe_endurance import replay
    from sisyphus.lif.world import Site

    policy = Response(expand(coefficients()), 0.16, 0.46)
    with Rollout(nthread=1) as pool:
        w = World(pool, 1, n=2, stagger=0, strength=FAST, delay=0.04, record=True)
        w.network.set_echo(0.46 / FAST, LAG)
        w.network.emit(0, 0, 100)
        assert list(leading(w, 0.46)) == [(2, 1, 3)]
        state = w.sites[1].state()
        for _ in range(14):
            advance(w, policy)
        x = np.array([r[1] for r in w.frames])
        for mask in [None, 2]:
            s = Site.load(state, pool, 1)
            _, frames = replay(
                s, policy, {2: 3, 2 + LAG: 46}, hide_at=mask, limit=len(x), record=True
            )
            np.testing.assert_array_equal(frames[:STRIDE], x[:STRIDE])
            assert s.memory[0] == 46
            if mask is None:
                np.testing.assert_array_equal(frames, x)
            else:
                assert not np.array_equal(frames, x)


def test_continuous_outcomes_split_early_landings_and_recoveries(tmp_path):
    import json
    from sisyphus.lif.compare_endurance import measure, contrast

    events = [
        dict(
            kind="landing",
            site=0,
            attempt=0,
            side="back",
            trigger="rollback",
            steep_s=2,
            planned=True,
        ),
        dict(kind="handoff", site=0, attempt=0, recovery_s=2.1),
        dict(
            kind="landing",
            site=0,
            attempt=1,
            side="front",
            trigger="fall",
            steep_s=None,
            planned=False,
        ),
    ]
    sites = {
        0: dict(phase="landed", site=dict(terminal="no_plan", steep_time=None)),
        1: dict(phase="push", site=dict(terminal="", steep_time=3)),
    }
    (tmp_path / "events.json").write_text(json.dumps(events))
    (tmp_path / "end.json").write_text(json.dumps(dict(sites=sites)))
    np.save(tmp_path / "x.npy", np.array([[3.0, 2.0], [4.3, 1.0], [2.0, 4.4]]))
    result = measure(tmp_path)
    assert result["counts"]["no_landing"] == 1
    assert result["counts"]["failed_searches"] == 1
    assert result["counts"]["matched_rises"] == 1
    assert result["metrics"]["upper_attempts"] == 2
    assert result["metrics"]["later_below_upper"] == 1
    assert result["metrics"]["upper_seconds"] == pytest.approx(0.1)
    assert contrast([result], [result])["net"]["ci"] == [0, 0]


def test_warning_replay_counts_once_per_attempt_and_keeps_censoring():
    from sisyphus.lif.probe_endurance import summarize

    upper = dict(reached=True, landing=None)
    early = dict(reached=False, landing="front")
    open_push = dict(reached=False, landing=None)
    report = summarize(
        [
            dict(seed=1, site=0, attempt=1, tick=501, intact=early, masked=upper),
            dict(seed=1, site=0, attempt=1, tick=4, intact=upper, masked=early),
            dict(seed=1, site=1, attempt=0, tick=77, intact=open_push, masked=open_push),
        ]
    )
    assert report["all"]["attempts"] == 2
    assert report["opening"]["intact"] == {"open": 1}
    assert report["later"]["early_change"]["mean"] == -1
