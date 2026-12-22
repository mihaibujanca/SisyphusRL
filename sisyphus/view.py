"""Shared side camera for films and interactive playback."""

import mujoco
import numpy as np


def side_camera(renderer, data, *, slope, debug_roll=False):
    renderer.update_scene(data, camera="side")
    # Keep the climber in view when the boulder escapes.
    centre = data.qpos[0] + np.clip(0.5 * (data.qpos[13] - data.qpos[0]), -0.65, 1.1)
    tilt = np.radians(slope)
    for camera in renderer.scene.camera:
        camera.pos[0], camera.pos[2] = centre, 1.20
        camera.forward[:] = [0.0, 0.996, -0.089]
        camera.up[:] = [np.sin(tilt), 0.088, np.cos(tilt) * 0.996]
    if debug_roll:
        # The rotation marker only exists in the renderer.
        ball = data.geom("ball")
        mark = ball.xpos + ball.xmat.reshape(3, 3) @ np.array([0.0, -0.6, 0.45])
        scene = renderer.scene
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.full(3, 0.037),
            mark,
            np.eye(3).flatten(),
            np.array([0.345, 0.296, 0.26, 1.0], np.float32),
        )
        scene.ngeom += 1
