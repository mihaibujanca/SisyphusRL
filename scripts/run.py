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


def rollout_frames(env, act, seconds, fps=50):
    obs, _ = env.reset(seed=0)
    for _ in range(int(seconds * fps)):
        obs, r, term, trunc, info = env.step(act(obs))
        yield env.render(), info
        if term:
            obs, _ = env.reset()


def cmd_video(args):
    import imageio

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
        if name == "eval":
            sp.add_argument("--episodes", type=int, default=5)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
