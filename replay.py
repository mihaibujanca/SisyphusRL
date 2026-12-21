# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mujoco==3.9.0", "numpy==2.4.6", "pillow==12.3.0"]
# ///
"""Re-simulate the saved Classic modes and render their side views at real speed."""

import argparse
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sisyphus.cycle import simulate as simulate_cycle
from sisyphus.evaluate_falls import run_batch
from sisyphus.loaded import loaded_take
from sisyphus.pause import run as run_pause
from sisyphus.reversals import CASES, MASS, MODES, SLOPE, make_body, simulate
from sisyphus.sequence import sequence_take

# Matched uncurated evaluations. Each produces a trace and CSV alongside the film.
BASELINES = {"heavy": (50.0, 9.0), "steep": (38.0, 11.0)}
DEFAULTS = ("normal", "fatigue", "divine")
TITLES = {
    "normal": "Normal climb",
    "fatigue": "Muscle fatigue",
    "divine": "Divine force",
    "slip": "Loss of grip",
    "combined": "Steeper summit + slip",
}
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


def side_view(renderer, data, *, debug_roll=False, slope=SLOPE):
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
    return Image.fromarray(renderer.render())


def render(mode, frames, start, path, *, debug_roll=False, mass=MASS, slope=SLOPE):
    continuous = mode in ("cycle", "loaded", "sequence")
    body = make_body("combined" if continuous else mode, mass=mass, slope=slope)
    model, data = body.model, body.data
    model.cam_fovy[0] = 32
    model.vis.quality.shadowsize = 2048
    panel = None if continuous else frame_panel(mode)
    width, view_height = (1280, 720) if mode == "sequence" else (WIDTH, HEIGHT)
    height = view_height if panel is None else panel.height
    number = font("Courier New Bold", 24)
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        "25",
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with (
        mujoco.Renderer(model, view_height, width) as renderer,
        subprocess.Popen(command, stdin=subprocess.PIPE) as encoder,
    ):
        for state in frames[1::2]:  # 50 Hz control, 25 fps playback
            data.time, data.qpos[:], data.qvel[:] = state[0], state[1:17], state[17:33]
            mujoco.mj_forward(model, data)
            frame = side_view(renderer, data, debug_roll=debug_roll, slope=slope)
            if panel is not None:
                panel.paste(frame, (0, HEADER))
                frame = panel.copy()
                ImageDraw.Draw(frame).text(
                    (WIDTH - 24, 31),
                    f"{state[14] - start:+.2f} m",
                    font=number,
                    fill="#F5F1EB",
                    anchor="rm",
                )
            encoder.stdin.write(frame.tobytes())
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, command)


def render_trace(source, path, *, debug_roll=False):
    """Render a recorded evaluation without rerunning the planner."""
    with np.load(source) as saved:
        if not {"frames", "start", "phase"} <= set(saved.files):
            raise ValueError(f"{source} is not a fall trace. Use SEED.npz, not a landing snapshot.")
        frames = saved["frames"]
        # Also show the last sample if the controller stopped on an odd tick.
        if len(frames) % 2:
            frames = np.concatenate((frames, frames[-1:]))
        render(
            "sequence",
            frames,
            saved["start"],
            path,
            debug_roll=debug_roll,
            mass=float(saved.get("mass", MASS)),
            slope=float(saved.get("slope", SLOPE)),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "modes",
        nargs="*",
        choices=(*BASELINES, *MODES, "cycle", "loaded", "sequence", "pause", "resume"),
        help="Use heavy or steep for four uncurated falls. Default: normal fatigue divine",
    )
    parser.add_argument("--fall-trace", type=Path, help="Render an evaluate_falls trial NPZ")
    parser.add_argument("--seconds", type=float, help="Duration of cycle mode (default 44 s)")
    parser.add_argument("--seed", type=int, help="Vary starting arms for cycle, pause or resume")
    parser.add_argument(
        "--pause-at", type=float, help="Seconds into Classic before pausing (default 4)"
    )
    parser.add_argument(
        "--debug-roll", action="store_true", help="Draw a dot on the stone to track its rotation"
    )
    parser.add_argument("--out", type=Path, help="New output directory")
    args = parser.parse_args()
    if args.fall_trace and args.modes:
        parser.error("Choose either --fall-trace or a replay mode")
    if args.seconds is not None and "cycle" not in args.modes:
        parser.error("--seconds applies to cycle mode only")
    if args.seed is not None and (
        args.seed < 0 or not {"cycle", "pause", "resume"}.intersection(args.modes)
    ):
        parser.error("--seed requires cycle, pause or resume and a nonnegative seed")
    if args.pause_at is not None and not {"pause", "resume"}.intersection(args.modes):
        parser.error("--pause-at requires pause or resume mode")
    if args.seconds is not None and (not np.isfinite(args.seconds) or args.seconds < 0.04):
        parser.error("Choose at least one frame (0.04 s)")
    if not shutil.which("ffmpeg"):
        parser.error("Install ffmpeg with libx264 to render MP4 files")
    folder = args.out or Path("runs/replays") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if folder.exists():
        parser.error(f"Choose a new directory. {folder} already exists.")
    folder.mkdir(parents=True)
    if args.fall_trace:
        path = folder / f"{args.fall_trace.stem}.mp4"
        render_trace(args.fall_trace, path, debug_roll=args.debug_roll)
        print(path.resolve(), flush=True)
        return
    for mode in dict.fromkeys(args.modes or DEFAULTS):
        path = folder / f"{mode}.mp4"
        if mode in ("pause", "resume"):
            seed = 180 if args.seed is None else args.seed
            at = 4.0 if args.pause_at is None else args.pause_at
            try:
                result, trace = run_pause(seed, at, film=True, resume_classic=mode == "resume")
            except ValueError as exc:
                parser.error(str(exc))
            if trace is None:
                parser.error(f"Cannot pause at {at:g} s on seed {seed} ({result['status']})")
            if mode == "resume":
                print(result, flush=True)
            source = folder / f"{mode}.npz"
            np.savez_compressed(source, **trace)
            render_trace(source, path, debug_roll=args.debug_roll)
            print(path.resolve(), flush=True)
            continue
        if mode in BASELINES:
            mass, slope = BASELINES[mode]
            run_batch(folder / mode, [100], mass=mass, slope=slope, handoff="hold", free=True)
            render_trace(folder / mode / "100.npz", path, debug_roll=args.debug_roll)
            print(path.resolve(), flush=True)
            continue
        extra = {}
        if mode == "sequence":
            frames, start, extra["phase"] = sequence_take()
        elif mode == "loaded":
            frames, start, extra["phase"] = loaded_take()
        elif mode == "cycle":
            frames, start, extra["phase"] = simulate_cycle(args.seconds or 44.0, seed=args.seed)
        else:
            frames, start = simulate(mode)
        np.savez_compressed(folder / f"{mode}.npz", frames=frames, start=start, **extra)
        render(mode, frames, start, path, debug_roll=args.debug_roll)
        print(path.resolve(), flush=True)


if __name__ == "__main__":
    main()
