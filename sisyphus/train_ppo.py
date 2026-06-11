"""Residual PPO on top of the scripted Sisyphus controller (CleanRL-style).

The policy outputs bounded residuals added to the scripted PD targets
(zero action = pure scripted controller, which survives ~30 s and pushes
~2 m). Reward pays for sustained uphill ball velocity, so the policy's job
is the trudge cadence and the over-lean fall the script can't fix.

  uv run python -m sisyphus.train_ppo --total-timesteps 2000000 --num-envs 8
"""

import argparse
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from .env import SisyphusEnv


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--total-timesteps", type=int, default=2_000_000)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--num-steps", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--update-epochs", type=int, default=10)
    p.add_argument("--num-minibatches", type=int, default=4)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--ckpt-every", type=int, default=200_000)
    p.add_argument("--run-name", default=None)
    p.add_argument("--init-from", default=None,
                   help="warm-start checkpoint; obs-dim surgery if it was "
                        "trained with fewer observation dims")
    return p.parse_args()


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)), nn.Tanh(),
            layer_init(nn.Linear(256, 256)), nn.Tanh(),
            layer_init(nn.Linear(256, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)), nn.Tanh(),
            layer_init(nn.Linear(256, 256)), nn.Tanh(),
            layer_init(nn.Linear(256, act_dim), std=0.01),
        )
        # gentle initial exploration: the scripted base is marginally stable,
        # std 0.6 residual noise knocks it over before it can demonstrate value
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), -1.0))

    def value(self, x):
        return self.critic(x)

    def action_value(self, x, action=None):
        mean = self.actor_mean(x)
        std = torch.exp(self.actor_logstd.expand_as(mean))
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample()
        logprob = dist.log_prob(action).sum(1)
        entropy = dist.entropy().sum(1)
        return action, logprob, entropy, self.critic(x)


def evaluate(agent, obs_rms, episodes=5, seed0=1000):
    """Deterministic eval on the raw env. agent=None -> scripted baseline."""
    env = SisyphusEnv()
    returns, progresses, lengths = [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed0 + ep)
        total, done = 0.0, False
        while not done:
            if agent is None:
                act = np.zeros(env.action_space.shape[0])
            else:
                o = obs if obs_rms is None else np.clip(
                    (obs - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8), -10, 10)
                with torch.no_grad():
                    act = agent.actor_mean(
                        torch.as_tensor(o, dtype=torch.float32)).numpy()
            obs, r, term, trunc, info = env.step(act)
            total += r
            done = term or trunc
        returns.append(total)
        progresses.append(info["ball_progress"])
        lengths.append(env.steps * env.dt)
    env.close()
    return (float(np.mean(returns)), float(np.mean(progresses)),
            float(np.mean(lengths)))


def main():
    args = parse_args()
    run_name = args.run_name or f"ppo_{int(time.time())}"
    out_dir = Path("runs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    base_ret, base_prog, base_len = evaluate(None, None)
    print(f"[baseline] scripted: return {base_ret:.1f}  "
          f"progress {base_prog:.2f} m  episode {base_len:.1f} s")

    envs = gym.vector.SyncVectorEnv(
        [lambda: SisyphusEnv() for _ in range(args.num_envs)])
    envs = gym.wrappers.vector.RecordEpisodeStatistics(envs)
    norm_obs = gym.wrappers.vector.NormalizeObservation(envs)
    envs = gym.wrappers.vector.NormalizeReward(norm_obs, gamma=args.gamma)
    obs_dim = envs.single_observation_space.shape[0]
    act_dim = envs.single_action_space.shape[0]

    agent = Agent(obs_dim, act_dim).to(device)
    if args.init_from:
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        sd, own = ckpt["agent"], agent.state_dict()
        for k, v in sd.items():
            if own[k].shape != v.shape:  # first layer: new input cols zero-init
                w = torch.zeros_like(own[k])
                w[:, : v.shape[1]] = v
                v = w
            own[k] = v
        agent.load_state_dict(own)
        mean, var, count = ckpt["obs_rms"]
        rms = norm_obs.obs_rms
        rms.mean[: mean.shape[0]], rms.var[: var.shape[0]] = mean, var
        rms.count = count
        print(f"warm-start {args.init_from}: {mean.shape[0]} -> {obs_dim} obs dims")
    optim = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    batch_size = args.num_envs * args.num_steps
    minibatch_size = batch_size // args.num_minibatches
    num_updates = args.total_timesteps // batch_size

    obs_buf = torch.zeros((args.num_steps, args.num_envs, obs_dim))
    act_buf = torch.zeros((args.num_steps, args.num_envs, act_dim))
    logp_buf = torch.zeros((args.num_steps, args.num_envs))
    rew_buf = torch.zeros((args.num_steps, args.num_envs))
    done_buf = torch.zeros((args.num_steps, args.num_envs))
    val_buf = torch.zeros((args.num_steps, args.num_envs))

    global_step = 0
    next_ckpt = args.ckpt_every
    obs, _ = envs.reset(seed=args.seed)
    obs = torch.as_tensor(obs, dtype=torch.float32)
    done = torch.zeros(args.num_envs)
    t0 = time.time()

    for update in range(1, num_updates + 1):
        frac = 1.0 - (update - 1) / num_updates
        for g in optim.param_groups:
            g["lr"] = frac * args.lr

        for step in range(args.num_steps):
            global_step += args.num_envs
            obs_buf[step] = obs
            done_buf[step] = done
            with torch.no_grad():
                action, logp, _, value = agent.action_value(obs.to(device))
            val_buf[step] = value.flatten().cpu()
            act_buf[step] = action.cpu()
            logp_buf[step] = logp.cpu()
            next_obs, reward, term, trunc, infos = envs.step(
                action.cpu().numpy())
            rew_buf[step] = torch.as_tensor(reward, dtype=torch.float32)
            done = torch.as_tensor(
                np.logical_or(term, trunc), dtype=torch.float32)
            obs = torch.as_tensor(next_obs, dtype=torch.float32)
            if "episode" in infos:
                mask = infos["_episode"]
                rs = infos["episode"]["r"][mask]
                ls = infos["episode"]["l"][mask]
                if len(rs):
                    print(f"step {global_step}: ep_return {np.mean(rs):.1f} "
                          f"ep_len {np.mean(ls):.0f} "
                          f"({global_step / (time.time() - t0):.0f} sps)")

        with torch.no_grad():
            next_value = agent.value(obs.to(device)).flatten().cpu()
        adv = torch.zeros_like(rew_buf)
        lastgae = 0.0
        for t in reversed(range(args.num_steps)):
            nextnonterm = 1.0 - (done if t == args.num_steps - 1 else done_buf[t + 1])
            nextval = next_value if t == args.num_steps - 1 else val_buf[t + 1]
            delta = rew_buf[t] + args.gamma * nextval * nextnonterm - val_buf[t]
            adv[t] = lastgae = (delta + args.gamma * args.gae_lambda
                                * nextnonterm * lastgae)
        ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, obs_dim)
        b_act = act_buf.reshape(-1, act_dim)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)
        b_val = val_buf.reshape(-1)

        idx = np.arange(batch_size)
        for _ in range(args.update_epochs):
            np.random.shuffle(idx)
            for start in range(0, batch_size, minibatch_size):
                mb = idx[start:start + minibatch_size]
                _, newlogp, entropy, newval = agent.action_value(
                    b_obs[mb].to(device), b_act[mb].to(device))
                ratio = (newlogp.cpu() - b_logp[mb]).exp()
                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((newval.cpu().flatten() - b_ret[mb]) ** 2).mean()
                ent_loss = entropy.mean().cpu()
                loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * ent_loss
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optim.step()

        if global_step >= next_ckpt or update == num_updates:
            obs_rms = norm_obs.obs_rms
            ckpt = out_dir / f"ckpt_{global_step}.pt"
            torch.save({"agent": agent.state_dict(),
                        "obs_rms": (obs_rms.mean, obs_rms.var, obs_rms.count),
                        "step": global_step}, ckpt)
            class _RMS:  # evaluate() wants .mean/.var
                pass
            rms = _RMS()
            rms.mean, rms.var = obs_rms.mean, obs_rms.var
            ev_ret, ev_prog, ev_len = evaluate(agent, rms, episodes=3)
            print(f"[ckpt {global_step}] eval: return {ev_ret:.1f} "
                  f"progress {ev_prog:.2f} m  episode {ev_len:.1f} s "
                  f"(baseline {base_ret:.1f} / {base_prog:.2f} m)  -> {ckpt}")
            next_ckpt += args.ckpt_every

    envs.close()
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
