"""Compare learned strides and their sensitivity to losing ground on the heavy hill."""

import argparse
import json
from pathlib import Path

import numpy as np
from mujoco.rollout import Rollout

from .evaluate_falls import Trial


class StrideResponse:
    """Scale the policy's existing periodic input by downhill stone speed."""

    def __init__(self, policy, gain):
        if not policy.frequency:
            raise ValueError("The push policy needs a stride clock")
        if not np.isfinite(gain) or gain < -1:
            raise ValueError("Gain must be finite and at least -1")
        self.policy = policy
        self.gain = gain

    def action(self, weights, obs, time=0.0):
        # Push observations contain pelvis vx and stone vx relative to the pelvis.
        speed = obs[..., 13] + obs[..., 28]
        if self.gain == 0 or (np.ndim(speed) == 0 and speed >= 0):
            return self.policy.action(weights, obs, time)
        downhill = np.clip(-speed, 0.0, 1.0)
        scale = 1 + self.gain * downhill**2
        # The preview scores many observations together. Keep the saved weights intact.
        rhythm = weights[..., -2:, :] * scale[..., None, None]
        feedback = weights[..., :-2, :]
        feedback = np.broadcast_to(feedback, (*rhythm.shape[:-2], *feedback.shape[-2:]))
        adjusted = np.concatenate((feedback, rhythm), axis=-2)
        return self.policy.action(adjusted, obs, time)


def configure(cycle, gait, gain):
    """Use the same controller live, in the shortlist and in the exact handoff check."""
    for actor in (cycle.attempt.actor, cycle.search.push):
        actor.select(gait)
        actor.policy = StrideResponse(actor.policy, gain)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[136])
    parser.add_argument("--gains", nargs="+", type=float, default=[0.0, 10.0])
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    with Rollout(nthread=6) as pool:
        for gait in ("classic", "stoic"):
            for gain in args.gains:
                folder = args.folder / f"{gait}_{gain}"
                folder.mkdir()
                with (folder / "results.jsonl").open("w") as results:
                    for seed in args.seeds:
                        trial = Trial(pool, 6, seed, folder, free=True, mass=50, handoff="hold")
                        configure(trial, gait, gain)
                        (row,) = trial.run(1)
                        print(
                            json.dumps(dict(gait=gait, gain=gain, **row)), file=results, flush=True
                        )
                        print(gait, gain, seed, row["side"], row["outcome"], flush=True)


if __name__ == "__main__":
    main()
