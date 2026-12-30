"""Build a self-contained, interactive 3D crowd from the Heavy reference."""

import argparse
import base64
import json
import webbrowser
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np
from mujoco.rollout import Rollout

from sisyphus.cycle import Cycle

VIEWER = Path(__file__).parent / "sisyphus" / "crowd"
SEEDS = (100, 101, 102, 103)
SLOPE = 9


def loop_poses(poses, first_slide):
    """Match two uphill strides and dissolve the edit over 0.4 seconds of playback."""

    # Compare joint angles and translations on the two approaches to the crest.
    # A roll may have taken the pelvis through a whole turn. The unmarked
    # sphere's rotation is independent of the stride.
    def approach(end):
        return np.arange(end - 150, end - 10)

    first, last = approach(first_slide), approach(len(poses))
    delta = poses[first, None, :15] - poses[last, :15]
    delta[:, :, 2] = np.angle(np.exp(1j * delta[:, :, 2]))
    delta[:, :, [0, 1, 13, 14]] *= 4
    cost = np.sum(delta**2, axis=2)
    # Include the neighbouring steps so the two poses are moving the same way.
    score = sum(cost[k : k + 120, k : k + 120] for k in range(0, 21, 2))
    i, j = np.unravel_index(score.argmin(), score.shape)
    start, stop = first[i], last[j]
    clip = poses[start:stop].copy()
    difference = poses[stop : stop + 20] - clip[:20]
    difference[:, 2] = np.angle(np.exp(1j * difference[:, 2]))
    # Match the stone's orientation at the join without changing its spin rate.
    difference[:, 15] -= difference[0, 15]
    t = np.linspace(0, 1, 20)[:, None]
    clip[:20] += difference * (1 - t) ** 2 * (1 + 2 * t)
    return clip


def record(cycle):
    """Collect a complete slide, recovery and return to the top."""
    poses = []
    first = None
    for _ in range(round(80 / cycle.body.dt)):
        previous = cycle.phase
        cycle.step()
        if previous == "push" and cycle.phase == "slide":
            if first is not None:
                return loop_poses(np.array(poses), first)
            first = len(poses)
        poses.append(cycle.body.data.qpos.copy())
    raise RuntimeError("Heavy did not reach a second rollback in 80 simulated seconds")


def geometry(model):
    """Read the actual shapes, lateral offsets and crest profile from MuJoCo."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    shapes = []
    for i in np.flatnonzero(model.geom_bodyid):
        geom = model.geom(i)
        shapes.append(
            dict(
                name=geom.name,
                shape=mujoco.mjtGeom(geom.type[0]).name.removeprefix("mjGEOM_").lower(),
                y=data.geom_xpos[i, 1],
                size=geom.size.tolist(),
            )
        )
    profile = []
    for name in ("incline0", "incline1", "incline2", "summit"):
        geom = model.geom(name)
        corner = geom.size * [-1, 0, 1]
        point = geom.pos + data.geom(name).xmat.reshape(3, 3) @ corner
        profile.append(point[[0, 2]].tolist())
    # End the level summit where it meets the base plane again.
    x, z = profile[-1]
    profile.append([x + z / np.tan(np.radians(SLOPE)), 0])
    return shapes, profile


def transforms(model, poses):
    """Pack one planar transform per moving geom per tick for GPU playback."""
    data = mujoco.MjData(model)
    moving = np.flatnonzero(model.geom_bodyid)
    frames = np.empty((len(poses), len(moving), 4), dtype="<f4")
    for frame, pose in zip(frames, poses):
        data.qpos[:] = pose
        mujoco.mj_fwdPosition(model, data)
        frame[:, :2] = data.geom_xpos[moving][:, [0, 2]]
        # All rotations are about y. The torso capsule has a fixed half-turn
        # about x in the XML, which leaves its shape unchanged.
        frame[:, 2:] = data.geom_xmat[moving][:, [0, 6]]
    return frames


def build():
    clips = []
    with Rollout(nthread=6) as pool:
        for seed in SEEDS:
            print(f"Recording Heavy, seed {seed}…", flush=True)
            cycle = Cycle(pool, 6, seed=seed, mass=50, slope=SLOPE, handoff="hold")
            poses = record(cycle)
            clips.append(transforms(cycle.body.model, poses))
    shapes, profile = geometry(cycle.body.model)
    # Duplicate frame zero so the last tick interpolates into the first.
    frames = np.concatenate([np.concatenate([clip, clip[:1]]) for clip in clips])
    return dict(
        shapes=shapes,
        profile=profile,
        slope=SLOPE,
        dt=cycle.body.dt,
        lengths=[len(clip) for clip in clips],
        frames=base64.b64encode(frames).decode("ascii"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-open", action="store_true", help="Only write the HTML file")
    args = parser.parse_args()
    scene = build()
    page = (VIEWER / "index.html").read_text()
    page = page.replace("/* SCENE */", json.dumps(scene))
    page = page.replace("/* VIEWER */", (VIEWER / "viewer.js").read_text())
    folder = Path("runs/crowd") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    path = (folder / "Sisyphus.html").resolve()
    path.write_text(page)
    print(path, flush=True)
    if not args.no_open:
        webbrowser.open(path.as_uri())


if __name__ == "__main__":
    main()
