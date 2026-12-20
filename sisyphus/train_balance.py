"""Cross-entropy search with a performance-based disturbance curriculum."""

import argparse
import csv
import json
from pathlib import Path
import time

import mujoco
from mujoco.rollout import Rollout
import numpy as np

from .balance import NeuralBalancePolicy, make_policy, push_schedule, stable
from .humanoid import Humanoid


def simulate(body, pool, workers, candidates, pushes):
    """Every candidate sees the same trials. The body starts at rest."""
    m, d = body.model, body.data
    trials, steps = pushes.shape[:2]
    batch = len(candidates) * trials
    policy = make_policy(body, np.repeat(candidates, trials, axis=0))
    state = np.tile(np.r_[d.time, d.qpos, d.qvel], (batch, 1))
    inputs = np.empty((batch, body.substeps, m.nu + 6 * m.nbody))
    total = np.zeros(batch)
    passed = np.ones(batch, dtype=bool)
    head_offset = m.geom("head").pos[2]
    spec = mujoco.mjtState
    for t in range(steps):
        # FULLPHYSICS packs time, positions and velocities for this servo model.
        obs = body.observation(state[:, 1:1 + m.nq], state[:, 1 + m.nq:])
        action = policy.action(obs)
        targets = body.low + (action + 1) * 0.5 * (body.high - body.low)
        inputs[:, :, :m.nu] = targets[:, None, :]
        force = pushes[:, t].reshape(trials, -1)
        inputs[:, :, m.nu:] = np.tile(force, (len(candidates), 1))[:, None, :]
        trajectory, _ = pool.rollout(
            m, workers, state, inputs,
            control_spec=spec.mjSTATE_CTRL | spec.mjSTATE_XFRC_APPLIED,
        )
        state = trajectory[:, -1]
        height = (state[:, 2] + head_offset * np.cos(state[:, 3])) / body.standing_height
        vx, vz, omega = state[:, 1 + m.nq:4 + m.nq].T
        speed_sq = vx**2 + vz**2
        total += np.clip(height, 0, 1) / (1 + speed_sq + (head_offset * omega)**2)
        if t >= steps - round(1 / body.dt):
            passed &= stable(height, vx, vz, omega)

    return (total / steps).reshape(-1, trials), passed.reshape(-1, trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--architecture", choices=["linear", "mlp", "rnn"], default="linear")
    parser.add_argument("--push-seed", type=int, help="Separate schedule seed for paired comparisons")
    parser.add_argument("--recurrent-std", type=float, default=0.1,
                        help="Initial search scale for the hidden-to-hidden weights only")
    args = parser.parse_args()
    if args.generations < 1 or args.threads < 1:
        parser.error("Generations and threads must be positive")
    if args.recurrent_std <= 0 or not np.isfinite(args.recurrent_std):
        parser.error("--recurrent-std must be positive and finite")
    args.run.mkdir(parents=True, exist_ok=False)
    (args.run / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    body = Humanoid()
    rng = np.random.default_rng(args.seed)
    push_rng = rng if args.push_seed is None else np.random.default_rng(args.push_seed)
    workers = [mujoco.MjData(body.model) for _ in range(args.threads)]
    mean = np.zeros((body.observe().size, body.model.nu))
    if args.architecture != "linear":
        mean = np.zeros(NeuralBalancePolicy.shape(body, args.architecture == "rnn"))
    std = np.full_like(mean, 0.4)
    if args.architecture == "rnn":
        # A dense recurrent matrix compounds the effect of exploration every step.
        std[-NeuralBalancePolicy.width:] = args.recurrent_std
    limit = 2.0
    start = time.perf_counter()

    def trials(n, seconds):
        return np.stack([push_schedule(body, push_rng, limit, round(seconds / body.dt))
                         for _ in range(n)])

    with Rollout(nthread=args.threads) as pool, (args.run / "history.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["generation", "seconds", "limit_Ns", "mean_reward", "stable_of_32"])
        for generation in range(1, args.generations + 1):
            population = rng.normal(mean, std, size=(48, *mean.shape))
            population[0] = mean
            scores, _ = simulate(body, pool, workers, population, trials(4, 5))
            elite = population[np.argsort(scores.mean(axis=1))[-8:]]
            mean = elite.mean(axis=0)
            std = np.maximum(0.035, 0.7 * std + 0.3 * elite.std(axis=0))
            if generation % 5 == 0 or generation == args.generations:
                reward, stable = simulate(body, pool, workers, mean[None], trials(32, 8))
                passed = int(stable.sum())
                row = [generation, round(time.perf_counter()-start, 1),
                       round(limit, 3), round(reward.mean(), 4), passed]
                writer.writerow(row)
                f.flush()
                print(*row, flush=True)
                np.save(args.run / f"gen_{generation}.npy", mean)
                if passed >= 26:
                    limit *= 1.5
        np.save(args.run / "policy.npy", mean)


if __name__ == "__main__":
    main()
