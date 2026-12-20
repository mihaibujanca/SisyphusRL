"""Evaluate deterministic actions on the same starts for every checkpoint."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from .stand import STARTS, StandEnv


def evaluate(env, agent, seed):
    obs, _ = env.reset(seed=seed)
    rewards, stable = [], []
    while True:
        action, _ = agent.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        vx, vz, omega = env.body.data.qvel[:3]
        stable.append(info["relative_height"] >= 0.95 and
                      np.hypot(vx, vz) < 0.25 and abs(omega) < 0.5)
        if terminated or truncated:
            break

    window = round(1 / env.body.dt)
    success = len(stable) >= window and all(stable[-window:])
    return {"start": env.start, "seed": seed, "mean_reward": np.mean(rewards),
            "stable_final_second": success}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--episodes", type=int, default=20, help="Episodes per start")
    parser.add_argument("--seed", type=int, default=10000, help="First evaluation seed")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    torch.set_num_threads(1)
    agent = PPO.load(args.policy, device="cpu")
    writer = csv.DictWriter(sys.stdout, ["start", "seed", "mean_reward", "stable_final_second"])
    writer.writeheader()
    for start in STARTS:
        env = StandEnv(start)
        successes = 0
        for seed in range(args.seed, args.seed + args.episodes):
            row = evaluate(env, agent, seed)
            writer.writerow(row)
            successes += row["stable_final_second"]
        print(f"{start}  {successes}/{args.episodes} stable", file=sys.stderr)
        env.close()


if __name__ == "__main__":
    main()
