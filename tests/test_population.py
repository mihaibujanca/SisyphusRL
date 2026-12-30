"""The group uses the same local sensor, memory and pulse pair as a two-site run."""

import numpy as np
import pytest
from mujoco.rollout import Rollout

from sisyphus.lif.echo import LAG, Response, advance, expand
from sisyphus.lif.network import edges
from sisyphus.lif.population import population


def test_complete_graph_has_one_reciprocal_pair_per_distinct_pair():
    links = edges(16, "complete")
    assert len(links) == len(set(links)) == 120
    assert all(i < j for i, j in links)
    assert edges(2, "complete") == edges(2, "pair")
    assert all(sum(i in edge for edge in links) == 15 for i in range(16))


def test_populations_sum_two_waves_without_self_feedback():
    model = Response(expand(np.ones((6, 2, 5))), 0.16, 0.46)
    with Rollout(nthread=1) as pool:
        w = population(pool, 1, model, n=4, topology="complete", seed=100, stagger=0)
        assert len(w.network.links) == 12
        w.network.emit(0, 0, 20)
        w.network.emit(0, 2, 40)
        assert set(w.network.pending) == {15, 15 + LAG}
        for _ in range(4):
            rows = advance(w, model)
            assert all(not any(r["action"]) for r in rows.values())
        np.testing.assert_allclose([r["incoming"] for r in rows.values()], [1.2, 1.8, 0.6, 1.8])
        assert len({id(s.memory) for s in w.sites.values()}) == 4
        assert all(any(r["action"]) for r in advance(w, model).values())
        np.testing.assert_allclose(
            sorted(x for _, x, _ in w.network.pending[15 + LAG]), [9.2] * 3 + [18.4] * 3
        )


def test_gain_scales_the_physical_waves_and_preserves_starts():
    model = Response(expand(np.ones((6, 2, 5))), 0.16, 0.46)
    with Rollout(nthread=1) as pool:
        options = dict(n=3, seed=101, topology="complete", stagger=0.2)
        off = population(pool, 1, model, **options, gain=0)
        half = population(pool, 1, model, **options, gain=0.5)
        for i in off.sites:
            np.testing.assert_array_equal(off.sites[i].body.data.qpos, half.sites[i].body.data.qpos)
        for w in [off, half]:
            w.network.emit(0, 0, 100.0)
        assert not off.network.pending
        assert [x for _, x, _ in half.network.pending[15]] == [1.5, 1.5]
        assert [x for _, x, _ in half.network.pending[15 + LAG]] == pytest.approx([23, 23])


def test_busiest_window_counts_distinct_sites_and_excludes_endpoint():
    from sisyphus.lif.compare_population import most_sites

    events = np.zeros((100, 4), bool)
    assert most_sites(events, 50) == dict(sites=0, start_s=None)
    events[[0, 5, 50], 0] = True
    events[10, 1] = True
    events[55, 2] = True
    events[60, 3] = True
    assert most_sites(events, 50) == dict(sites=3, start_s=0.2)


def test_matched_time_only_uses_shared_complete_cycles(tmp_path):
    import json
    from sisyphus.lif.compare_population import compare

    paths = [tmp_path / "a", tmp_path / "b"]
    for path, order in zip(paths, [[np.nan, 0.5, 0.75, 1.0], [1.0, 0.75, 0.25, np.nan]]):
        path.mkdir()
        (path / "start.json").write_text(json.dumps({"sites": {"0": {}, "1": {}}}))
        (path / "events.json").write_text("[]")
        np.savez(
            path / "population.npz",
            order=order,
            time=np.arange(4) * 0.02,
            landings=np.zeros((4, 2), bool),
        )
    series, common = compare(paths)
    assert common.tolist() == [False, True, True, False]
    assert [s[-1]["matched_order"] for s in series] == [0.625, 0.5]
    (paths[1] / "start.json").write_text(json.dumps({"sites": {"0": {"seed": 2}, "1": {}}}))
    with pytest.raises(ValueError, match="Match initial"):
        compare(paths)


def test_ring_can_thin_complete_network_one_distance_at_a_time():
    from sisyphus.lif.abstract import Parameters, simulate

    previous = set()
    for radius in range(1, 9):
        links = edges(16, "ring", radius=radius)
        covered = {tuple(sorted(edge)) for edge in links}
        assert previous < covered
        assert len(links) == len(covered) == 8 * min(2 * radius, 15)
        assert all(sum(i in edge for edge in links) == min(2 * radius, 15) for i in range(16))
        previous = covered
    assert covered == set(edges(16, "complete"))
    assert edges(7, "ring", radius=3) == edges(7, "complete")
    with pytest.raises(ValueError):
        edges(16, "ring", radius=9)
    with pytest.raises(ValueError):
        edges(16, "grid", radius=2)
    a = simulate(Parameters(seconds=5, topology="complete"))
    b = simulate(Parameters(seconds=5, topology="ring", radius=8))
    np.testing.assert_array_equal(a["spikes"], b["spikes"])


def test_stone_gap_counts_only_downhill_and_keeps_recovered_intervals():
    from sisyphus.lif.compare_population import separation

    poses = np.zeros((5, 2, 16))
    poses[:, 0, 13] = [10, -5, -5.1, -7, -1]
    poses[:, 1, 13] = [0, -6, -7, -8, -9]
    gap = separation(poses)
    assert gap["stones_behind_at_end"] == [1]
    assert gap["separation"] == [
        dict(site=0, start_s=0.06, end_s=0.1),
        dict(site=1, start_s=0.04, end_s=0.1),
    ]
