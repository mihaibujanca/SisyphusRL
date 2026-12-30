"""Mechanism checks, independent of ignored runs or learned residual checkpoints."""

import json
import numpy as np
import pytest
import torch
from mujoco.rollout import Rollout
from sisyphus.lif.abstract import Parameters, simulate
from sisyphus.lif.network import edges, Network
from sisyphus.lif.analysis import collective
from sisyphus.lif.world import World, Source, STRIDE
from sisyphus.lif.policy import Policy, targets, collect, update, decide, advantages
from sisyphus.lif.report import anticipation
from sisyphus.cycle import Cycle


@pytest.fixture
def pool():
    with Rollout(nthread=2) as pool:
        yield pool


def test_free_period_reset_refractory_and_heterogeneity():
    p = Parameters(n=2, seconds=4, threshold=2, reset=0.1, strength=0, noise=0)
    r = simulate(p, initial=0.1, frequencies=[1, 0.5])
    np.testing.assert_array_equal(np.flatnonzero(r["spikes"][:, 0]), [60, 160, 260, 360])
    np.testing.assert_array_equal(np.flatnonzero(r["spikes"][:, 1]), [160, 360])
    assert np.all(r["voltage"][60:101, 0] == 0.1)
    assert r["voltage"][101, 0] > 0.1


def test_network_delay_and_simultaneous_events():
    assert edges(2, "pair") == edges(2, "ring") == [(0, 1)]
    assert len(edges(9, "grid")) == 12
    assert (2, 3) not in edges(8, "grid", 3)
    assert len(edges(5, "chain")) == 4
    net = Network()
    net.wire(edges(3, "chain"), 0.25, 4)
    for i in [0, 2]:
        net.emit(1, i, 4.0)
    assert not net.arrivals(4)
    assert net.arrivals(5) == [(1, 1.0, 0), (1, 1.0, 2)]
    p = Parameters(n=2, topology="pair", seconds=0.6, strength=2, delay=0.05, noise=0)
    r = simulate(p, initial=[1, 0])
    assert list(zip(*np.nonzero(r["spikes"]))) == [(1, 0), (6, 1)]


def test_anti_phase_order_and_censored_edges():
    time = np.arange(12, dtype=float)
    events = np.zeros((12, 2), bool)
    events[1::4, 0] = True
    events[3::4, 1] = True
    m, stats = collective(time, events, [(0, 1)], 2.0)
    assert stats["mean_order"] == pytest.approx(0.0)
    assert stats["edges"][0]["plv"] == pytest.approx(1.0)
    assert stats["mean_adjacent_cos"] == pytest.approx(-1.0)
    assert np.isnan(m["order"][:3]).all()
    assert stats["cascades"][0]["size"] == 6


def test_frozen_motor_unchanged_and_local_only(pool):
    w = World(pool, 2, n=2, stagger=0)
    c = Cycle(pool, 2, seed=100, mass=50, handoff="hold")
    local = w.sites[0]
    state = local.sense()
    w.intervene("shock", 0, amplitude=12)
    w.intervene("source", 1, mode="periodic", period=1.0)
    w.remove(1)
    np.testing.assert_array_equal(local.sense(), state)
    other = World(pool, 2, n=1, stagger=0)
    for _ in range(10):
        for _ in range(STRIDE):
            c.step()
        other.step()
        np.testing.assert_array_equal(c.body.data.qpos, other.sites[0].body.data.qpos)
    w.step()
    assert local.sensed == 12
    assert not local.body.data.qfrc_applied.any()
    w.step()
    assert local.sensed == 0


def test_real_impulse_rise_branch_and_tape(pool, tmp_path):
    live = World(pool, 2)
    for _ in range(80):
        live.step()
    path = tmp_path / "before.json"
    live.save(path)
    live.step()
    event = live.events[-1]
    assert event["kind"] == "landing" and event["planned"] and event["impulse"] > 0
    assert live.sites[1].cycle.phase == "rise"
    live.save(tmp_path / "rise.json")
    clone = World.load(tmp_path / "rise.json", pool)
    for _ in range(5):
        assert live.step() == clone.step()
    arrival = live.events[-1]
    assert arrival["tick"] == event["tick"] + 15
    assert arrival["amplitude"] == pytest.approx(event["impulse"] * 0.12)
    # Remove the source on both branches. Only tape should still play the recorded shock.
    tape = World.load(path, pool)
    silent = World.load(path, pool)
    tape.replay(live.events)
    tape.remove(1)
    silent.remove(1)
    for _ in range(6):
        tape.step()
        silent.step()
    np.testing.assert_array_equal(tape.sites[0].body.data.qpos, live.sites[0].body.data.qpos)
    assert not np.array_equal(tape.sites[0].body.data.qpos, silent.sites[0].body.data.qpos)


def test_failed_search_never_resets_or_erases_history(pool, monkeypatch):
    w = World(pool, 2, n=1, stagger=0, seed=118)
    monkeypatch.setattr(Cycle, "plan_recovery", lambda c: None)
    w.sites[0].memory = [0.5]
    rows, _ = collect(w, None, 200)
    assert rows[-1]["terminal"] == "no_plan" and rows[-1]["reward"] < 0
    assert w.sites[0].memory == [0.5]
    assert w.events[-1]["trigger"] == "fall"


@pytest.mark.parametrize("mode", ["noisy", "quasi", "random", "periodic"])
def test_sources_and_omissions(mode):
    source = Source(mode=mode, period=0.2, omit=1)
    rng = np.random.default_rng(42)
    source.start(rng, 5)
    pulses = [source.sample(rng, t) for t in range(100)]
    assert not any(a for a, _ in pulses)
    assert sum(o for _, o in pulses) > 2


def test_prediction_labels_are_strictly_post_decision_and_censored():
    y, mask = targets([0, 1, 0, 0], (1, 2))
    assert y[:, 0].tolist() == [0, 1, 0, 0]
    assert y[:3, 1].tolist() == [1, 1, 0]
    assert mask[:, 1].tolist() == [True, True, True, False]
    assert advantages([0.0, 1.0], [0.0, 0.0], 0.0)[0] > 0.98


@pytest.mark.parametrize("mode", ["reactive", "recurrent", "predictive"])
def test_shared_update_and_memory_interventions(pool, tmp_path, mode):
    torch.manual_seed(4)
    p = Policy(mode, 12)
    w = World(pool, 2, stagger=0.3)
    w.intervene("source", 0, period=0.5, omit=0.2)
    rows, h = collect(w, p, 22, explore=True)
    opt = torch.optim.Adam(p.parameters())
    losses = update(p, opt, w, h, chunk=12, epochs=1)
    assert bool(losses["prediction"]) == (mode == "predictive")
    assert p.actor.weight.abs().sum() > 0
    assert bool(w.sites[0].memory) == (mode != "reactive")
    json.dumps(anticipation([r for r in rows if r["site"] == 0], 2), allow_nan=False)
    p.save(tmp_path / "policy.pt")
    w.save(tmp_path / "state.json")
    copy = World.load(tmp_path / "state.json", pool)
    restored = Policy.load(tmp_path / "policy.pt")
    assert collect(copy, restored, 5)[0] == collect(w, p, 5)[0]
    state = w.sites[0].sense()
    other = w.sites[1].memory.copy()
    w.intervene("forget", 0)
    assert not w.sites[0].memory and w.sites[1].memory == other
    np.testing.assert_array_equal(w.sites[0].sense(), state)
    decide(p, w.sites[0], ablate=True)
    assert not w.sites[0].memory


def test_topology_freeze_and_replacement(pool):
    w = World(pool, 2)
    w.intervene("disconnect", 0, target=1)
    assert (0, 1) not in w.network.links and (1, 0) in w.network.links
    w.intervene("connect", 0, target=1, strength=0.5, delay=0.4)
    assert w.network.links[0, 1] == (0.5, 20)
    w.intervene("freeze", 0, enabled=True)
    state = w.sites[0].sense()
    w.step()
    np.testing.assert_array_equal(state, w.sites[0].sense())
    w.intervene("replace", 0, seed=105)
    assert w.sites[0].body.data.time == 0
    w.intervene("capacity", 0, scale=0.85)
    w.intervene("add", 2, seed=110)
    assert len(w.sites) == 3


def test_cluster_merges_and_splits():
    from sisyphus.lif.analysis import clusters

    phase = np.array([[0, 0, np.pi], [0, 0.1, 0.2], [0, np.pi, np.nan]])
    np.testing.assert_array_equal(
        clusters(phase, edges(3, "chain")), [[0, 0, 2], [0, 0, 0], [0, 1, -1]]
    )


def test_local_exploration_independent_of_population_and_predictor(pool):
    a = World(pool, 2, n=1)
    b = World(pool, 2, n=2, strength=0)
    torch.manual_seed(10)
    r = Policy()
    torch.manual_seed(10)
    p = Policy("predictive")
    solo, _ = collect(a, r, 8, explore=True)
    pair, _ = collect(b, p, 8, explore=True)
    for x, y in zip(solo, pair[::2]):
        assert x["action"] == y["action"]
        assert x["progress"] == y["progress"]
