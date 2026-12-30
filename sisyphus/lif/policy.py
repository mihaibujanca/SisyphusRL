"""Small shared actor-critic with private histories and optional future-arrival labels."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from .world import SENSORS, ACTIONS

HORIZONS = (5, 20, 60)


class Policy(nn.Module):
    def __init__(self, mode="recurrent", hidden=48):
        super().__init__()
        if mode not in ("reactive", "recurrent", "predictive"):
            raise ValueError(mode)
        self.mode, self.hidden = mode, hidden
        self.encode = nn.Sequential(nn.Linear(SENSORS, hidden), nn.Tanh())
        self.gru = None if mode == "reactive" else nn.GRU(hidden, hidden)
        self.actor = nn.Linear(hidden, ACTIONS)
        self.critic = nn.Linear(hidden, 1)
        self.predict = nn.Linear(hidden, len(HORIZONS)) if mode == "predictive" else None
        # The mean starts at the frozen Classic motor. A range of update-gate
        # biases provides slow as well as fast channels at 10 Hz.
        with torch.no_grad():
            self.actor.weight.zero_()
            self.actor.bias.zero_()
            if self.gru is not None:
                self.gru.bias_ih_l0[hidden : 2 * hidden].copy_(torch.linspace(0, 6, hidden))

    def forward(self, x, memory):
        z = self.encode(x)
        if self.gru is not None:
            z, memory = self.gru(z, memory)
        logits = self.predict(z) if self.predict is not None else None
        return self.actor(z), self.critic(z).squeeze(-1), logits, memory

    def save(self, path):
        torch.save(dict(mode=self.mode, hidden=self.hidden, weights=self.state_dict()), path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(data["mode"], data["hidden"])
        model.load_state_dict(data["weights"])
        return model.eval()


@torch.no_grad()
def decide(policy, site, *, explore=False, ablate=False):
    """No population handle is passed to the network. All forecasts precede integration."""
    if ablate:
        site.memory = []
    if site.primer:
        if policy.gru is not None and not ablate:
            # Prime from independent Classic prehistories, avoiding a shared
            # zero-state clock at the moment coupling is switched on.
            x = torch.tensor(site.primer)[:, None]
            site.memory = policy(x, torch.zeros(1, 1, policy.hidden))[3].flatten().tolist()
        site.primer = []
    obs = torch.from_numpy(site.sense())
    memory = torch.zeros(policy.hidden) if ablate or not site.memory else torch.tensor(site.memory)
    mean, value, logits, state = policy(obs.view(1, 1, -1), memory.view(1, 1, -1))
    if policy.gru is not None and not ablate:
        site.memory = state.flatten().tolist()
    dist = Normal(mean.flatten(), 0.15)
    raw = dist.mean
    if explore:
        noise = site.exploration.standard_normal(ACTIONS, dtype=np.float32)
        raw = raw + dist.stddev * torch.from_numpy(noise)
    record = dict(
        obs=obs, memory=memory, value=value.item(), raw=raw, logp=dist.log_prob(raw).sum().item()
    )
    forecast = logits.sigmoid().flatten().tolist() if logits is not None else []
    return raw.tanh().numpy(), forecast, record


def collect(world, policy, steps, *, explore=False, ablate=False):
    histories = {i: [] for i in world.sites}
    rows = []
    for _ in range(steps):
        sample = {}
        if policy is not None:
            for i, site in world.sites.items():
                if not site.terminal and not site.frozen:
                    sample[i] = decide(policy, site, explore=explore, ablate=ablate)
        batch = world.step({i: a for i, (a, _, _) in sample.items()})
        for i, row in batch.items():
            row["forecast"] = []
            if i in sample:
                _, row["forecast"], record = sample[i]
                if explore:
                    histories[i].append(dict(**row, **record))
            rows.append(row)
        if not batch and explore:
            break
    return rows, histories


def targets(arrivals, horizons=HORIZONS):
    """At t, predict events in [t,t+h). Arrival t is applied AFTER decision t."""
    counts = torch.cat((torch.zeros(1), torch.as_tensor(arrivals, dtype=torch.float).cumsum(0)))
    t = torch.arange(len(arrivals))[:, None]
    end = t + torch.tensor(horizons)
    valid = end <= len(arrivals)
    return (counts[end.clamp_max(len(arrivals))] > counts[t]).float(), valid


def advantages(rewards, values, bootstrap, gamma=0.997, lam=0.99):
    # One uninterrupted local history. Landings never truncate the return.
    gae = 0.0
    result = []
    for reward, value in zip(reversed(rewards), reversed(values)):
        gae = reward + gamma * bootstrap - value + gamma * lam * gae
        result.append(gae)
        bootstrap = value
    return torch.tensor(result[::-1], dtype=torch.float32)


def update(policy, optimizer, world, histories, *, chunk=512, epochs=3, aux=0.2):
    """Clipped PPO on contiguous single-site sequences. No shared returns or critic inputs."""
    sequences = []
    for i, history in histories.items():
        if not history:
            continue
        site = world.sites[i]
        with torch.no_grad():
            if site.terminal:
                bootstrap = 0.0
            else:
                x = torch.from_numpy(site.sense()).view(1, 1, -1)
                h = torch.tensor(site.memory or [0.0] * policy.hidden).view(1, 1, -1)
                bootstrap = policy(x, h)[1].item()
        values = [r["value"] for r in history]
        adv = advantages([r["reward"] for r in history], values, bootstrap)
        labels, valid = targets([r["incoming"] > 0 for r in history])
        for start in range(0, len(history), chunk):
            s = slice(start, start + chunk)
            sequences.append(
                (history[s], adv[s], (adv + torch.tensor(values))[s], labels[s], valid[s])
            )
    if not sequences:
        raise ValueError("No active samples")
    losses = []
    for _ in range(epochs):
        optimizer.zero_grad()
        for seq, adv, returns, labels, valid in sequences:
            x = torch.stack([r["obs"] for r in seq])
            memory = seq[0]["memory"].view(1, 1, -1)
            mean, value, logits, _ = policy(x[:, None], memory)
            dist = Normal(mean[:, 0], 0.15)
            raw = torch.stack([r["raw"] for r in seq])
            logp = dist.log_prob(raw).sum(-1)
            ratio = (logp - torch.tensor([r["logp"] for r in seq])).exp()
            active = torch.tensor([r["active"] for r in seq])
            actor = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
            actor = (actor * active).sum() / active.sum().clamp_min(1)
            critic = (value[:, 0] - returns).square().mean()
            pred = torch.tensor(0.0)
            if logits is not None and valid.any():
                pred = nn.functional.binary_cross_entropy_with_logits(
                    logits[:, 0][valid], labels[valid]
                )
            loss = actor + 0.5 * critic + aux * pred
            (loss / len(sequences)).backward()
            losses.append([actor.item(), critic.item(), pred.item()])
        nn.utils.clip_grad_norm_(policy.parameters(), 0.5, error_if_nonfinite=True)
        optimizer.step()
    return dict(zip(("actor", "critic", "prediction"), np.mean(losses, axis=0).tolist()))
