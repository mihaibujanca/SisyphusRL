"""Landing selection and feedback for the active phase of a get-up."""

import numpy as np

ENTRY_STEPS = 25  # 0.5 s at 50 Hz
SETTLE_STEPS = 70


def knock_down(body, balance, seed):
    """Continue running the balancer during and after a single torso push."""
    balance.reset()
    body.reset()
    rng = np.random.default_rng(seed)
    impulse = rng.choice([-1, 1]) * rng.uniform(75, 110)
    for t in range(round(3.5 / body.dt)):
        pushing = round(0.4 / body.dt) <= t < round(0.5 / body.dt)
        body.data.body("torso").xfrc_applied[0] = impulse / 0.1 if pushing else 0
        body.advance(balance.action(body.observe()))
    return impulse


def fallen_side(body):
    if body.head_height < 0.45 * body.standing_height:
        return "front" if np.sin(body.data.qpos[2]) > 0 else "back"
    return None


class RisePolicy:
    """Choose once from the observed landing, then run open-loop until handoff."""

    def __init__(self, path):
        with np.load(path) as data:
            self.plan = data["plan"]
            self.obs = data["obs"]
            self.entries = data["entries"]
            self.labels = data["labels"]

    def select(self, obs):
        delta = self.obs - obs
        delta[:, 13:] *= 0.1
        nearest = np.argmin(np.sum(delta**2, axis=1))
        label = self.labels[nearest]
        if label == 0:
            return self.plan
        return np.vstack((np.tile(self.entries[label-1], (ENTRY_STEPS, 1)), self.plan))

    def prefix(self, obs):
        """Shared landing and settling commands before the active rise."""
        plan = self.select(obs)
        return plan[:len(plan) - len(self.plan) + SETTLE_STEPS]


def distance_squared(error):
    """Treat velocity differences as 100 ms of motion."""
    return np.sum(error[..., :12]**2, axis=-1) + 0.01 * np.sum(error[..., 12:]**2, axis=-1)


def demonstration_spread(reference):
    """Estimate natural variation via leave-one-out nearest neighbors per step."""
    if len(reference) == 1:
        return np.zeros(reference.shape[1])
    spread = []
    for states in reference.transpose(1, 0, 2):
        distances = distance_squared(states[:, None] - states[None, :])
        np.fill_diagonal(distances, np.inf)
        spread.append(np.percentile(distances.min(axis=1), 90))
    return np.array(spread)


class RiseFeedback:
    """Track the nearest successful demonstration at the current control step."""

    def __init__(self, path):
        with np.load(path) as data:
            self.actions = data["actions"]
            self.reference = data["reference"]
            self.gains = data["gains"]
        self.spread = demonstration_spread(self.reference)

    def action(self, obs, step):
        # Recover pitch from the wrap-safe observation. Score matches with
        # velocities scaled to about 100 ms of motion, as in RisePolicy.
        state = np.r_[obs[0], np.arctan2(obs[1], obs[2]), obs[3:]]
        error = state - self.reference[:, step]
        error[:, 1] = (error[:, 1] + np.pi) % (2*np.pi) - np.pi
        distance = distance_squared(error)
        nearest = np.argmin(distance)
        delta = error[nearest] @ self.gains[nearest, step]
        # Small differences between successful examples need less correction.
        d = distance[nearest]
        weight = d / (d + self.spread[step] + 1e-14)
        return np.clip(self.actions[step] + weight * delta, -1, 1)
