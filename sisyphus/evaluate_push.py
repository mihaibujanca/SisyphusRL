"""Measure continued pushing, falls and palm contact on fresh starts."""

import argparse
import csv
import sys

import mujoco
from mujoco.rollout import Rollout
import numpy as np

from .push import STYLES, ContactAudit, PushController, palm_position, push_body, rollout, trials


def sole_clearance(state):
    """Height of the lowest corner of each foot box in the slope frame."""
    hip = state[..., 4:10:3] - state[..., 3:4]
    shin = hip + state[..., 5:10:3]
    foot = shin + state[..., 6:10:3]
    ankle_z = state[..., 2:3] - .40 * (np.cos(hip) + np.cos(shin))
    centre = ankle_z + .02 * np.sin(foot) - .025 * np.cos(foot)
    return centre - .14 * np.abs(np.sin(foot)) - .02 * np.abs(np.cos(foot))


def gait_metrics(body, states):
    """Measure the established stride after the first second, if available."""
    vertical = np.arctan2(-body.model.opt.gravity[0], -body.model.opt.gravity[2])
    feet = sole_clearance(states)
    clearance = np.percentile(feet, 95, axis=0)
    elbows = np.rad2deg(np.abs(states[..., 11:14:2])).mean(axis=0)
    return dict(lean_deg=np.rad2deg(states[..., 3] - vertical).mean(axis=0),
                elbow_l_deg=elbows[:, 0], elbow_r_deg=elbows[:, 1],
                sole_l_p95_m=clearance[:, 0], sole_r_p95_m=clearance[:, 1],
                airborne_fraction=(feet > .003).all(axis=-1).mean(axis=0))


def evaluate(body, pool, workers, policy, weights, initial, steps, blind=False):
    start = initial[0]
    audit = ContactAudit(body.model, len(start)) if body.model.nsensor > 2 else None
    poses = []
    settle = round(1 / body.dt) if steps > round(1 / body.dt) else 0
    consecutive = np.zeros(len(start), dtype=int)
    fallen = np.zeros(len(start), dtype=bool)
    contact = np.zeros(len(start))
    radius = body.model.geom("ball").size[0]
    slip = reverse = uphill = height_sum = reach_sum = high = 0.
    offset = body.model.geom("head").pos[2]
    for i, (state, forces) in enumerate(rollout(
        body, pool, workers, policy, weights, initial, steps, blind=blind, measure=audit
    ), 1):
        if audit is not None and i > settle:
            poses.append(state[:, :14].copy())
        height = state[:, 2] + offset * np.cos(state[:, 3])
        consecutive = (consecutive + 1) * (height < .60 * body.standing_height)
        fallen |= consecutive >= round(.10 / body.dt)
        contact += np.linalg.norm(forces, axis=1) > 1
        # Pure rolling in the slope frame means vx = radius * spin rate.
        slip += np.abs(state[:, 30] - radius * state[:, 32]) * body.dt
        reverse += np.maximum(-state[:, 30], 0.) * body.dt
        z, reach = palm_position(state)
        loads = np.maximum(forces[:, ::3], 0.)
        uphill += loads.sum(axis=1)
        height_sum += (z * loads).sum(axis=1)
        reach_sum += (reach * loads).sum(axis=1)
        high += ((z > 0) * loads).sum(axis=1)
        if i == steps // 2:
            mid = state[:, 14].copy()
    advance = state[:, 14] - start[:, 14]
    result = dict(ball_m=advance, late_m=state[:, 14] - mid, body_m=state[:, 1] - start[:, 1],
                  fell=fallen, palm_fraction=contact / steps)
    loaded = np.where(uphill > 0., uphill, np.nan)
    result.update(palm_z_m=height_sum / loaded, reach_m=reach_sum / loaded,
                  above_center=high / loaded, slip_m=slip, rollback_m=reverse)
    if audit is not None:
        result.update(audit.metrics())
        result.update(gait_metrics(body, np.stack(poses)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help=f"Checkpoint path or style ({', '.join(STYLES)})")
    parser.add_argument("--seed", type=int, default=120000)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seconds", type=float, default=12)
    parser.add_argument("--level", type=float, default=1.)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--mass", type=float, default=38., help="Boulder mass in kilograms")
    parser.add_argument("--audit", action="store_true",
                        help="Measure propulsion by body part at every 2 ms physics step")
    args = parser.parse_args()
    body = push_body(audit=args.audit, mass=args.mass)
    steps = round(args.seconds / body.dt)
    if args.episodes < 1 or args.threads < 1 or steps < 2:
        parser.error("Use positive episode and thread counts and at least two control steps")
    controller = PushController(body, args.checkpoint)
    seeds = range(args.seed, args.seed + args.episodes)
    initial = trials(body, seeds, args.level, steps)
    workers = [mujoco.MjData(body.model) for _ in range(args.threads)]
    with Rollout(nthread=args.threads) as pool:
        result = evaluate(body, pool, workers, controller.policy, controller.weights,
                          initial, steps, args.blind)
    writer = csv.writer(sys.stdout)
    writer.writerow(["seed", *result])
    writer.writerows(zip(seeds, *result.values()))


if __name__ == "__main__":
    main()
