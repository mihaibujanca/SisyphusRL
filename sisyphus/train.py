"""Train a standing policy. Each invocation writes to a new run directory."""

import argparse
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from .stand import STARTS, StandEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--start", choices=(*STARTS, "mixed"), default="mixed")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, required=True, help="Minimum training steps")
    parser.add_argument("--init", type=Path, help="Start from a compatible PPO checkpoint")
    parser.add_argument("--save-every", type=int, default=0,
                        help="Save an intermediate policy every N steps (0 disables)")
    args = parser.parse_args()
    if args.save_every < 0:
        parser.error("--save-every must be nonnegative")
    if args.steps < 1:
        parser.error("--steps must be positive")

    torch.set_num_threads(1)
    env = StandEnv(args.start)
    if args.init:
        agent = PPO.load(args.init, env=env, device="cpu", seed=args.seed, verbose=1)
    else:
        agent = PPO("MlpPolicy", env, device="cpu", seed=args.seed, n_steps=512, verbose=1)

    args.run.mkdir(parents=True, exist_ok=False)
    config = vars(args) | {"rollout_steps": agent.n_steps}
    (args.run / "config.json").write_text(json.dumps(config, default=str, indent=2) + "\n")
    callback = None
    if args.save_every:
        callback = CheckpointCallback(args.save_every, str(args.run), name_prefix="policy")
    agent.learn(total_timesteps=args.steps, callback=callback)
    agent.save(args.run / "policy.zip")
    env.close()


if __name__ == "__main__":
    main()
