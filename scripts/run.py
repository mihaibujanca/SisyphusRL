"""Run the Sisyphus sim: interactive viewer, MP4 render, or checkpoint eval.

  uv run mjpython scripts/run.py view            # interactive (mjpython required on macOS)
  uv run python  scripts/run.py video --seconds 30 --out sisyphus.mp4
  uv run python  scripts/run.py eval --ckpt runs/<name>/ckpt_*.pt
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sisyphus import SisyphusEnv  # noqa: E402


def policy_from_ckpt(path, env):
    import torch

    from sisyphus.train_ppo import Agent

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    # dim-aware: a v2 (35-dim) checkpoint drives in the 37-dim doomed world
    # by slicing — the first 35 features are unchanged
    dim = ckpt["agent"]["actor_mean.0.weight"].shape[1]
    agent = Agent(dim, env.action_space.shape[0])
    agent.load_state_dict(ckpt["agent"])
    agent.eval()
    mean, var = ckpt["obs_rms"][0], ckpt["obs_rms"][1]

    def act(obs):
        o = np.clip((obs[:dim] - mean) / np.sqrt(var + 1e-8), -10, 10)
        with torch.no_grad():
            return agent.actor_mean(torch.as_tensor(o, dtype=torch.float32)).numpy()

    return act


def value_from_ckpt(path):
    """V(s) from a checkpoint's critic, dim-aware like policy_from_ckpt."""
    import torch

    from sisyphus.train_ppo import Agent

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    dim = ckpt["agent"]["critic.0.weight"].shape[1]
    agent = Agent(dim, 10)
    agent.load_state_dict(ckpt["agent"])
    agent.eval()
    mean, var = ckpt["obs_rms"][0], ckpt["obs_rms"][1]

    def V(obs):
        o = np.clip((obs[:dim] - mean) / np.sqrt(var + 1e-8), -10, 10)
        with torch.no_grad():
            return float(agent.critic(torch.as_tensor(o, dtype=torch.float32)))

    return V


def rollout_frames(env, act, seconds, fps=50):
    obs, _ = env.reset(seed=0)
    for _ in range(int(seconds * fps)):
        obs, r, term, trunc, info = env.step(act(obs))
        yield env.render(), info
        if term:
            obs, _ = env.reset()


class Panel:
    """1280x180 value-vs-reality strip: V(s) in gold (what he believes),
    realized discounted return G in gray (what the world pays), thin white
    instantaneous reward, red stamina. Rolling 30 s window; attempt ends
    annotated. All artists are static — per frame only the xlim slides."""

    def __init__(self, dt, t_arr, v, g, r, stam, events):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self.dt = dt
        self.fig, ax = plt.subplots(figsize=(12.8, 1.8), dpi=100)
        self.fig.subplots_adjust(left=0.045, right=0.995, top=0.92, bottom=0.13)
        self.fig.patch.set_facecolor("black")
        ax.set_facecolor("black")
        for s in ax.spines.values():
            s.set_color("0.3")
        ax.tick_params(colors="0.5", labelsize=7)
        ax.plot(t_arr, r, color="white", lw=0.5, alpha=0.5)
        ax.plot(t_arr, g, color="0.6", lw=1.8, label="what the world pays  G")
        ax.plot(t_arr, v, color="#ffd700", lw=1.8, label="what he believes  V(s)")
        lo = min(np.min(v), np.min(g)) - 0.5
        hi = max(np.max(v), np.max(g)) + 0.5
        ax.set_ylim(lo, hi)
        for (te, n, best) in events:
            ax.axvline(te, color="#cc4444", lw=0.8, alpha=0.8)
            ax.text(te, hi - 0.06 * (hi - lo), f" attempt {n} — best {best:.1f} m",
                    color="#cc8888", fontsize=7, va="top")
        ax2 = ax.twinx()
        ax2.set_ylim(0, 1.05)
        ax2.plot(t_arr, stam, color="#d03030", lw=1.0, alpha=0.9)
        ax2.set_yticks([])
        ax.legend(loc="upper left", fontsize=7, frameon=False,
                  labelcolor=["0.7", "#ffd700"])
        self.ax, self.ax2 = ax, ax2

    def frame(self, t):
        self.ax.set_xlim(t - 30.0, t + 0.01)
        self.fig.canvas.draw()
        img = np.asarray(self.fig.canvas.buffer_rgba())[..., :3]
        return img


def caption_img():
    """'Il faut imaginer Sisyphe heureux.' as an RGBA overlay strip."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12.8, 1.2), dpi=100)
    fig.patch.set_alpha(0.0)
    fig.text(0.5, 0.5, "Il faut imaginer Sisyphe heureux.",
             ha="center", va="center", fontsize=26, style="italic",
             color="white", family="serif")
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return img


def cmd_video_overlay(args):
    import imageio

    env = SisyphusEnv(render_mode="rgb_array")
    act = policy_from_ckpt(args.ckpt, env)
    V = value_from_ckpt(args.value_ckpt or args.ckpt)
    n = int(args.seconds * 50)

    # pass 1: trajectory only (deterministic), collect the panel series
    obs, _ = env.reset(seed=0)
    v_arr, r_arr, st_arr, term_arr, events = [], [], [], [], []
    attempts, best = 1, 0.0
    for t in range(n):
        v_arr.append(V(obs))
        obs, r, term, trunc, info = env.step(act(obs))
        r_arr.append(r)
        st_arr.append(info["stamina"])
        term_arr.append(term)
        if info["attempts"] > attempts:
            events.append(((t + 1) * env.dt, attempts, best))
            attempts = info["attempts"]
        best = info["best_x"]
        if term:
            obs, _ = env.reset()
            attempts = 1
    # realized discounted return, reset across deaths
    g_arr = np.zeros(n)
    acc = 0.0
    for t in reversed(range(n)):
        acc = r_arr[t] + (0.0 if term_arr[t] else 0.99 * acc)
        g_arr[t] = acc
    t_arr = (np.arange(n) + 1) * env.dt
    # the critic was trained on normalized rewards (the scale sigma is not in
    # the checkpoint): one least-squares gain converts V to raw-return units.
    # Calibrated on average — the local belief/reality gaps remain honest.
    v_arr = np.array(v_arr)
    k = max(float(v_arr @ g_arr) / max(float(v_arr @ v_arr), 1e-8), 0.01)
    panel = Panel(env.dt, t_arr, k * v_arr, g_arr,
                  np.clip(np.array(r_arr), -2, 8), np.array(st_arr), events)
    cap = caption_img() if args.caption else None

    # pass 2: identical rollout, render + composite
    obs, _ = env.reset(seed=0)
    with imageio.get_writer(args.out, fps=50, quality=8) as w:
        for t in range(n):
            obs, r, term, trunc, info = env.step(act(obs))
            frame = np.vstack([env.render(), panel.frame((t + 1) * env.dt)])
            if cap is not None and t >= n - 150:
                a = cap[..., 3:].astype(np.float32) / 255.0
                y0 = 540
                roi = frame[y0:y0 + cap.shape[0]]
                roi[:] = (roi * (1 - a) + cap[..., :3] * a).astype(np.uint8)
            w.append_data(frame)
            if term:
                obs, _ = env.reset()
    print(f"wrote {args.out}  attempts={info.get('attempts')} "
          f"best={info.get('best_x', 0):.2f} m")


def cmd_video(args):
    import imageio

    if args.overlay:
        if not args.ckpt:
            raise SystemExit("--overlay requires --ckpt")
        return cmd_video_overlay(args)
    env = SisyphusEnv(render_mode="rgb_array")
    act = policy_from_ckpt(args.ckpt, env) if args.ckpt else (lambda obs: np.zeros(10))
    with imageio.get_writer(args.out, fps=50, quality=8) as w:
        last = {}
        for frame, info in rollout_frames(env, act, args.seconds):
            w.append_data(frame)
            last = info
    print(f"wrote {args.out}  boulders={last.get('boulders')} "
          f"progress={last.get('ball_progress', 0):.2f} m")


def cmd_view(args):
    import mujoco.viewer

    env = SisyphusEnv()
    act = policy_from_ckpt(args.ckpt, env) if args.ckpt else (lambda obs: np.zeros(10))
    obs, _ = env.reset(seed=0)
    with mujoco.viewer.launch_passive(env.model, env.data) as v:
        while v.is_running():
            t0 = time.time()
            obs, r, term, trunc, info = env.step(act(obs))
            if term:
                obs, _ = env.reset()
            v.sync()
            time.sleep(max(0.0, env.dt - (time.time() - t0)))


def cmd_eval(args):
    env = SisyphusEnv()
    act = policy_from_ckpt(args.ckpt, env) if args.ckpt else (lambda obs: np.zeros(10))
    returns = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=ep)
        total, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(act(obs))
            total += r
            done = term or trunc
        returns.append(total)
        print(f"ep {ep}: return {total:.1f} boulders {info['boulders']} "
              f"progress {info['ball_progress']:.2f} m")
    print(f"mean return {np.mean(returns):.1f}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in [("video", cmd_video), ("view", cmd_view), ("eval", cmd_eval)]:
        sp = sub.add_parser(name)
        sp.add_argument("--ckpt", default=None)
        sp.set_defaults(fn=fn)
        if name == "video":
            sp.add_argument("--seconds", type=float, default=30)
            sp.add_argument("--out", default="sisyphus.mp4")
            sp.add_argument("--overlay", action="store_true",
                            help="value-vs-reality chart panel under the frame")
            sp.add_argument("--value-ckpt", default=None,
                            help="checkpoint for the overlay critic "
                                 "(default: --ckpt; use the v2 ckpt for the "
                                 "hopeful teleport-world believer)")
            sp.add_argument("--caption", action="store_true",
                            help='closing "Il faut imaginer Sisyphe heureux."')
        if name == "eval":
            sp.add_argument("--episodes", type=int, default=5)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
