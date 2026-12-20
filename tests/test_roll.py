import mujoco
from mujoco.rollout import Rollout
import numpy as np
import pytest

from sisyphus.evaluate_push import evaluate
from sisyphus.push import STYLES, PushController, palm_position, push_body, trials


def test_changing_mass_scales_inertia_and_preserves_the_scene():
    a, b = push_body(), push_body(mass=60)
    np.testing.assert_array_equal(a.model.opt.gravity, b.model.opt.gravity)
    np.testing.assert_array_equal(a.model.geom_size, b.model.geom_size)
    np.testing.assert_array_equal(a.model.body_mass[:-1], b.model.body_mass[:-1])
    assert b.model.body("ball").mass[0] == 60.
    np.testing.assert_allclose(b.model.body("ball").inertia, a.model.body("ball").inertia * 60/38)
    for invalid in (0., -1., np.nan, np.inf):
        with pytest.raises(ValueError):
            push_body(mass=invalid)


def test_palm_positions_match_mujoco():
    b = push_body()
    d = b.data
    d.qpos[2] += .2
    d.qpos[9:13] += [.3, -.15, -.2, .4]
    mujoco.mj_forward(b.model, d)
    state = np.r_[d.time, d.qpos, d.qvel]
    z, forward = palm_position(np.stack((state, state)))
    for i, side in enumerate(("l", "r")):
        palm = d.geom(f"paddle_{side}").xpos
        shoulder = d.body(f"uarm_{side}").xpos
        np.testing.assert_allclose(z[:, i], palm[2] - d.geom("ball").xpos[2])
        np.testing.assert_allclose(forward[:, i], palm[0] - shoulder[0])


def test_style_selection_keeps_the_live_state_and_elapsed_steps():
    b = push_body()
    actor = PushController(b, "stoic")
    actor.step()
    d = b.data
    before = np.r_[d.time, d.qpos, d.qvel, d.ctrl, actor.forces, actor.steps]
    for name in ("low", "thigh", "braced", "classic", "stoic"):
        actor.select(name)
        with np.load(STYLES[name]) as saved:
            np.testing.assert_array_equal(actor.weights, saved["weights"])
        np.testing.assert_array_equal(np.r_[d.time, d.qpos, d.qvel, d.ctrl, actor.forces, actor.steps],
                                      before)


def test_stoic_rolls_with_high_hands_under_disturbance():
    b = push_body(mass=50, audit=True)
    actor = PushController(b, "stoic")
    start = trials(b, [571000], 1., 300)
    with Rollout() as pool:
        result = evaluate(b, pool, [b.data], actor.policy, actor.weights, start, 300)
    assert not result["fell"][0]
    assert result["late_m"][0] > 1.
    assert result["palm_z_m"][0] > .07
    assert result["reach_m"][0] > .35
    assert result["palm_share"][0] > .9
    assert result["slip_m"][0] < .01


def test_sole_clearance_matches_oriented_foot_boxes():
    from sisyphus.evaluate_push import sole_clearance

    b = push_body()
    d = b.data
    d.qpos[2:9] = [.4, .2, -.8, .45, .6, -.35, -.1]
    mujoco.mj_forward(b.model, d)
    measured = sole_clearance(np.r_[d.time, d.qpos, d.qvel])
    for i, side in enumerate(("l", "r")):
        name = f"foot_{side}"
        g = d.geom(name)
        extent = np.abs(g.xmat.reshape(3, 3)[2]) @ b.model.geom(name).size
        assert measured[i] == pytest.approx(g.xpos[2] - extent)


def test_braced_keeps_both_elbows_extended_and_transfers_weight():
    b = push_body(mass=50, audit=True)
    actor = PushController(b, "braced")
    start = trials(b, [571000], 1., 300)
    with Rollout() as pool:
        r = evaluate(b, pool, [b.data], actor.policy, actor.weights, start, 300)
    assert r["late_m"][0] > 1.
    assert r["lean_deg"][0] > 10
    assert r["airborne_fraction"][0] < .02
    for side in ("l", "r"):
        assert r[f"elbow_{side}_deg"][0] < 6
        assert .01 < r[f"sole_{side}_p95_m"][0] < .12


def test_classic_shares_the_push_and_keeps_the_staggered_stride():
    b = push_body(audit=True)
    actor = PushController(b, "classic")
    d = b.data
    poses, gaps, loads = [], [], []
    start = d.qpos[13]
    for i in range(300):
        actor.step()
        if i >= 70:
            poses.append(d.qpos.copy())
            loads.append(actor.forces[::3].copy())
            gaps.append([mujoco.mj_geomDistance(
                b.model, d, b.model.geom(f"paddle_{side}").id, b.model.geom("ball").id, 1., None
            ) for side in ("l", "r")])
    q = np.stack(poses)
    assert d.qpos[13] - start > 2.5
    assert np.min(np.mean(loads, axis=0)) > 20.
    assert np.percentile(np.max(gaps, axis=1), 95) < .012
    assert np.ptp(q[:, 1]) > .10
    assert np.ptp(q[:, 7]) > 1.5 * np.ptp(q[:, 4])
