# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mujoco==3.9.0", "numpy==2.4.6", "pillow==12.3.0"]
# ///
"""Re-simulate the saved Classic modes and render their side views at real speed."""

import argparse
from datetime import datetime
from pathlib import Path
import shutil
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sisyphus.cycle import simulate as simulate_cycle
from sisyphus.loaded import loaded_take
from sisyphus.sequence import sequence_take
from sisyphus.reversals import CASES, MODES, make_body, simulate


DEFAULTS = ("normal", "fatigue", "divine")
TITLES = {"normal": "Normal climb", "fatigue": "Muscle fatigue", "divine": "Divine force",
          "slip": "Loss of grip", "combined": "Steeper summit + slip"}
WIDTH, HEIGHT, HEADER = 864, 450, 62


def font(name, size):
    path = Path("/System/Library/Fonts/Supplemental") / f"{name}.ttf"
    return ImageFont.truetype(path, size) if path.exists() else ImageFont.load_default(size=size)


def frame_panel(mode):
    panel = Image.new("RGB", (WIDTH, HEIGHT + HEADER), "#132331")
    draw = ImageDraw.Draw(panel)
    title = font("Arial Bold", 26)
    letter = chr(65 + CASES.index(MODES[mode]))
    draw.text((24, 30), letter, font=title, fill="#69E7CF", anchor="lm")
    draw.text((64, 30), TITLES[mode], font=title, fill="white", anchor="lm")
    draw.line((0, 0, WIDTH, 0), fill="#2E4154")
    draw.line((0, 0, 0, HEIGHT + HEADER), fill="#2E4154")
    return panel


def side_view(renderer, data, *, debug_roll=False):
    renderer.update_scene(data, camera="side")
    # Keep the climber in view when the boulder escapes.
    centre = data.qpos[0] + np.clip(.5 * (data.qpos[13] - data.qpos[0]), -.65, 1.1)
    for camera in renderer.scene.camera:
        camera.pos[0], camera.pos[2] = centre, 1.20
        camera.forward[:] = [0., .996, -.089]
        camera.up[:] = [.156, .088, .984]
    if debug_roll:
        # The rotation marker only exists in the renderer.
        ball = data.geom("ball")
        mark = ball.xpos + ball.xmat.reshape(3, 3) @ np.array([0., -.6, .45])
        scene = renderer.scene
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                           np.full(3, .037), mark, np.eye(3).flatten(),
                           np.array([.345, .296, .26, 1.], np.float32))
        scene.ngeom += 1
    return Image.fromarray(renderer.render())


def render(mode, frames, start, path, *, debug_roll=False):
    continuous = mode in ("cycle", "loaded", "sequence")
    body = make_body("combined" if continuous else mode)
    model, data = body.model, body.data
    model.cam_fovy[0] = 32
    model.vis.quality.shadowsize = 2048
    panel = None if continuous else frame_panel(mode)
    width, view_height = (1280, 720) if mode == "sequence" else (WIDTH, HEIGHT)
    height = view_height if panel is None else panel.height
    number = font("Courier New Bold", 24)
    command = ["ffmpeg", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", "25", "-i", "-", "-an",
               "-vcodec", "libx264", "-threads", "3", "-preset", "veryfast", "-crf", "15",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    with mujoco.Renderer(model, view_height, width) as renderer, \
            subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for state in frames[1::2]:  # 50 Hz control, 25 fps playback
            data.time, data.qpos[:], data.qvel[:] = state[0], state[1:17], state[17:33]
            mujoco.mj_forward(model, data)
            frame = side_view(renderer, data, debug_roll=debug_roll)
            if panel is not None:
                panel.paste(frame, (0, HEADER))
                frame = panel.copy()
                ImageDraw.Draw(frame).text((WIDTH - 24, 31), f"{state[14]-start:+.2f} m",
                                           font=number, fill="#F5F1EB", anchor="rm")
            encoder.stdin.write(frame.tobytes())
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modes", nargs="*", choices=(*MODES, "cycle", "loaded", "sequence"),
                        help="Default: normal fatigue divine")
    parser.add_argument("--seconds", type=float, help="Duration of cycle mode (default 44 s)")
    parser.add_argument("--seed", type=int, help="Vary the starting arms for cycle mode")
    parser.add_argument("--debug-roll", action="store_true",
                        help="Draw a dot on the stone to track its rotation")
    parser.add_argument("--out", type=Path, help="New output directory")
    args = parser.parse_args()
    if (args.seconds is not None or args.seed is not None) and "cycle" not in args.modes:
        parser.error("--seconds and --seed apply to cycle mode only")
    if args.seconds is not None and (not np.isfinite(args.seconds) or args.seconds < .04):
        parser.error("Choose at least one frame (0.04 s)")
    if not shutil.which("ffmpeg"):
        parser.error("Install ffmpeg with libx264 to render MP4 files")
    folder = args.out or Path("runs/replays") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if folder.exists():
        parser.error(f"Choose a new directory. {folder} already exists.")
    folder.mkdir(parents=True)
    for mode in dict.fromkeys(args.modes or DEFAULTS):
        extra = {}
        if mode == "sequence":
            frames, start, extra["phase"] = sequence_take()
        elif mode == "loaded":
            frames, start, extra["phase"] = loaded_take()
        elif mode == "cycle":
            frames, start, extra["phase"] = simulate_cycle(args.seconds or 44., seed=args.seed)
        else:
            frames, start = simulate(mode)
        np.savez_compressed(folder / f"{mode}.npz", frames=frames, start=start, **extra)
        path = folder / f"{mode}.mp4"
        render(mode, frames, start, path, debug_roll=args.debug_roll)
        print(path.resolve(), flush=True)


if __name__ == "__main__":
    main()
