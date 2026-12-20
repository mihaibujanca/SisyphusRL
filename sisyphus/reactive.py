"""A memoryless mixture of local motor controllers."""

import numpy as np


class ReactiveRise:
    """One observation in, ten normalized servo targets or a handoff out."""

    def __init__(self, path):
        with np.load(path) as data:
            self.gate = data["gate"]
            self.head = data["head"]
            self.motors = data["motors"]

    def action(self, obs):
        # The last feature is the intercept. No previous action or phase input.
        x = np.empty(len(obs) + 1)
        x[:-1] = obs
        x[-1] = 1
        choice = self.head[np.argmax(self.gate @ x)]
        if choice < 0:
            return None
        return np.clip(x @ self.motors[choice], -1, 1)
