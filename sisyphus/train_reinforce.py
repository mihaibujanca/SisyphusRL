"""Parameter-exploring policy gradients for recovery, using terminal success alone."""

import argparse
import csv
from pathlib import Path
import time

import mujoco
from mujoco.rollout import Rollout
import numpy as np

from .balance import make_policy
from .disturbances import sample
from .fit_landings import collect
from .reactive import ReactiveRise
from .stand import StandEnv
from .train_rise import Search


SCALE = np.r_[np.ones(13), np.full(13, 0.1)]
BIAS = 0.002


def checkpoint(actor, weights):
    """Fold shared changes into each local controller. No extra inference model."""
    active = actor.head >= 0
    motors = actor.motors[actor.head[active]].copy()
    center = actor.gate[active, :26] / (2 * SCALE)
    motors[:, :-1] += SCALE[:, None] * weights[:-1]
    motors[:, -1] += BIAS * weights[-1] - center @ weights[:-1]
    head = np.full_like(actor.head, -1)
    head[active] = np.arange(len(motors))
    return dict(gate=actor.gate, head=head, motors=motors)


def reset_bank(body, actor, starts):
    """Save physically reachable starts, including mid-recovery, without labels."""
    traces = []
    m, d = body.model, body.data
    for start in starts:
        mujoco.mj_resetData(m, d)
        d.time, d.qpos[:], d.qvel[:] = start[0], start[1:14], start[14:]
        mujoco.mj_forward(m, d)
        trace = []
        for _ in range(round(6 / body.dt)):
            action = actor.action(body.observe())
            if action is None:
                break
            trace.append(np.r_[d.time, d.qpos, d.qvel])
            body.advance(action)
        if trace:
            traces.append(np.stack(trace))
    return traces


def trials(body, bank, rng, count):
    states, forces, holds = [], [], []
    for _ in range(count):
        trace = bank[rng.integers(len(bank))]
        schedule = sample(body, rng, 32, start=rng.integers(1, 7))
        fraction = 0 if schedule.kind == "clean" or rng.random() < 0.15 else rng.uniform(0.25, 0.85)
        states.append(trace[int(fraction * len(trace))])
        forces.append(schedule.forces.reshape(32, -1))
        holds.append(schedule.hold)
    return np.stack(states), np.stack(forces), np.stack(holds)


def simulate(sim, actor, params, starts, forces, holds):
    """Evaluate every candidate on the same batch of initial states and events."""
    b, m = sim.body, sim.body.model
    n = len(starts)
    states = np.tile(starts, (len(params), 1))
    commands = np.empty((len(states), m.nu))
    inputs = np.zeros((len(states), b.substeps, m.nu + 6*m.nbody))
    centers = actor.gate[:, :26] / (2 * SCALE)
    idx = np.arange(len(states))
    handed = np.zeros(len(states), dtype=bool)
    spec = mujoco.mjtState
    for t in range(round(6 / b.dt)):
        s = states[idx]
        obs = b.observation(s[:, 1:14], s[:, 14:]).astype(float)
        x = np.c_[obs, np.ones(len(obs))]
        gate = (x @ actor.gate.T).argmax(axis=1)
        heads = actor.head[gate]
        active = heads >= 0
        handed[idx[~active]] = True
        idx = idx[active]
        if len(idx) == 0:
            break

        base = np.einsum("ni,nij->nj", x[active], actor.motors[heads[active]])
        phi = np.c_[obs[active]*SCALE - centers[gate[active]], np.full(len(idx), BIAS)]
        delta = np.einsum("ni,nij->nj", phi, params[idx // n])
        act = np.clip(base + delta, -1, 1)
        batch = inputs[:len(idx)]
        if t < forces.shape[1]:
            if t:
                held = holds[idx % n, t]
                act[held] = commands[idx[held]]
            commands[idx] = act
            batch[:, :, m.nu:] = forces[idx % n, t, None, :]
        elif t == forces.shape[1]:
            inputs[:, :, m.nu:] = 0
        batch[:, :, :m.nu] = (b.low + (act+1)*0.5*(b.high-b.low))[:, None, :]
        trajectory, _ = sim.pool.rollout(
            m, sim.workers, states[idx], batch,
            control_spec=spec.mjSTATE_CTRL | spec.mjSTATE_XFRC_APPLIED,
        )
        states[idx] = trajectory[:, -1]

    # End disturbances on transfer. Only the original four-second test pays.
    eligible = handed & (sim.height(states) >= 0.95 * b.standing_height)
    returns = np.zeros(len(states))
    if eligible.any():
        returns[eligible] = sim.handoff(states[eligible])
    return returns.reshape(len(params), n)


def train(sim, actor, starts, side, args):
    begin = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    bank = reset_bank(sim.body, actor, starts)
    # Reserve distinct landings from both the floor and knockdown starts.
    valid = trials(sim.body, bank[::5], rng, 192)
    training = [tr for i, tr in enumerate(bank) if i % 5]
    mean = np.zeros((27, 10))
    best = -1
    with (args.output / f"{side}.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["generation", "validation_successes", "trials", "elapsed_s"])
        for generation in range(args.generations+1):
            if generation % 5 == 0 or generation == args.generations:
                score = simulate(sim, actor, mean[None], *valid)[0]
                row = [generation, int(score.sum()), len(score), round(time.perf_counter()-begin, 1)]
                writer.writerow(row)
                stream.flush()
                print(side, *row, flush=True)
                if score.sum() > best:
                    best = score.sum()
                    np.savez_compressed(args.output / f"{side}.npz", **checkpoint(actor, mean))
            if generation == args.generations:
                break
            eps = rng.standard_normal((12, *mean.shape))
            sigma = 0.06 * (1 - 0.6 * generation / args.generations)
            candidates = mean + sigma * np.concatenate((eps, -eps))
            batch = trials(sim.body, training, rng, 12)
            scores = simulate(sim, actor, candidates, *batch).mean(axis=1)
            plus, minus = np.split(scores, 2)
            grad = np.einsum("n,nij->ij", plus-minus, eps) / (2 * len(eps) * sigma)
            # Normalize the update to keep exploration comparable across batches.
            rms = np.sqrt(np.mean(grad**2))
            if rms > 0:
                mean += 0.15 * sigma * grad / rms
    np.savez_compressed(args.output / f"{side}_last.npz", **checkpoint(actor, mean))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("balance", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--generations", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.threads, args.generations) < 1:
        parser.error("Use positive thread and generation counts")
    args.output.mkdir(parents=True, exist_ok=False)
    env = StandEnv()
    balance = make_policy(env.body, np.load(args.balance))
    starts = collect(env, balance, 64)
    with Rollout(nthread=args.threads) as pool:
        sim = Search(env.body, balance, pool, args.threads)
        for side in starts:
            train(sim, ReactiveRise(args.initial / f"{side}.npz"), starts[side], side, args)


if __name__ == "__main__":
    main()
