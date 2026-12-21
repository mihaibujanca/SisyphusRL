# Balance and recovery experiments

These training recipes document the earlier standalone skills. The current
[continuous controller](../README.md#how-the-loop-works) uses search at each
landing. Run commands from the repository root and use fresh output folders.
Models under `runs/` must be trained locally before use.

## Run an experiment

Use Python 3.12 and uv from the repository root.

```sh
uv sync --locked
uv run pytest -q
uv run python -m sisyphus.train runs/balance --start balance --steps 102400 --seed 0
uv run python -m sisyphus.evaluate runs/balance/policy.zip > runs/balance/eval.csv
```

To test transfer, initialize a new run from the balance checkpoint. Compare
against a fresh mixed run with the same total training budget.

```sh
uv run python -m sisyphus.train runs/transfer --init runs/balance/policy.zip --start mixed --steps 102400 --seed 1
uv run python -m sisyphus.train runs/scratch --start mixed --steps 204800 --seed 1
```

These budgets are examples. PPO finishes its current 512-step rollout before
saving. Each run has its own config.json and policy.zip. Loading with
`--init` carries over the optimizer and policy and starts a fresh step counter.
Run directories are ignored by Git and existing directories are never overwritten.

## Experiment design

- **Body** — [humanoid.xml](../sisyphus/humanoid.xml) specifies ten position
  servos, a freely rotating planar root and a 9° incline represented by tilted
  gravity. Each shin capsule ends 5 mm above the flat sole. The body collides
  with the plane and has no self-collision.
- **Motor interface** — [humanoid.py](../sisyphus/humanoid.py) maps ten actions
  in [-1, 1] to the full servo ranges at 50 Hz. Zero selects each range's
  midpoint. Observations contain pelvis height, pitch as sine and cosine,
  ten joint angles and all thirteen velocities. Horizontal position is omitted.
- **Task** — [stand.py](../sisyphus/stand.py) gives eight seconds per episode.
  `balance` perturbs the initial angular velocity. `front` and `back` simulate
  a fall and vary shoulder and knee targets before control begins. `mixed`
  samples the three uniformly. All starts use the same reward and horizon.
- **Reward** — Head height above the plane divided by head height in the
  upright reference pose, clipped to [0, 1]. A fall leaves the policy in
  control. Contacts and movement sequences have no special rules.
- **Evaluation** — [evaluate.py](../sisyphus/evaluate.py) tests deterministic
  actions for 20 seeds per start, beginning at 10000. It reports mean reward
  and whether the final second remained stable throughout. The initial benchmark
  defines stability as at least 95% reference height, pelvis speed below
  0.25 m/s and angular speed below 0.5 rad/s. These thresholds only affect
  reporting. A high reward with few stable finishes is useful evidence that
  height alone misses something.

## Extending the experiment

Keep the motor interface shared across tasks. A future target-position task
can append signed displacement to the observation and define its own objective.
Test handoffs by continuing from the actual physical state reached by the
preceding policy. Use resets only to sample independent training or evaluation
episodes. Recovery sees the boulder only at evaluation. [Pushing](pushing.md)
uses it during training as well. The high-level policy is a future experiment.

## Learning balance from disturbances

```sh
uv run python -m sisyphus.train_balance runs/pushes --seed 42
uv run python -m sisyphus.evaluate_balance runs/pushes/policy.npy > runs/pushes/test.csv
```

This experiment starts upright on the same slope. Two 100 ms pushes act on
random body centers at random times and angles in the plane of motion. Each
impulse is sampled between half the current limit and the limit. The limit
starts at 2 N·s. Every five generations, 26 or more stable finishes in 32 fresh
eight-second trials raise the limit by 50%. The final second must meet the
same stability criteria as the standing experiment. Falls leave the policy
in control for the rest of the trial.

[BalancePolicy](../sisyphus/balance.py) maps the 26 observed state deviations
to independent offsets from the standing targets for all ten servos. It has
no clock or access to the push schedule. The cross-entropy method ranks 48
candidate weight matrices on four common five-second trials per generation.
The score is relative head height capped at one, divided by one plus squared
pelvis speed and squared tangential speed from torso rotation. The best
eight candidates update the search distribution. Training uses native
parallel MuJoCo rollouts. Evaluation uses the ordinary Humanoid step.

Each run saves config.json, history.csv, intermediate weights and policy.npy.
The evaluator uses the same seed at all impulse limits so body parts, times
and directions match. A finish counts as stable even if the body fell earlier.
Use min_relative_height to distinguish avoiding a fall from recovering.

### Comparing feedback architectures

Use a separate seed for the pushes so changing the number of weights keeps
the sampled times, body parts and directions aligned between training runs.
The impulse limits still adapt to each policy's performance.

```sh
for model in linear mlp rnn; do
    uv run python -m sisyphus.train_balance "runs/$model" \
        --architecture "$model" --seed 42 --push-seed 123
    uv run python -m sisyphus.evaluate_balance "runs/$model/policy.npy" \
        > "runs/$model/test.csv"
done
```

All three use the same normalized state and joint targets. The MLP has one
16-unit tanh layer. The RNN feeds the last 16 activations back into this layer.
Subtracting the activation at zero input preserves the standing equilibrium.
The recurrent weights start with a smaller search standard deviation (0.1)
because the same weights act at every step. The search learns all weights.

Use `make_policy(body, np.load(path))` from `sisyphus.balance` to load any of
these policies. Call `policy.reset()` once at the beginning of each episode
to clear memory. Call `policy.action(body.observe())` at each control step.
Keep a separate policy instance for each independent simulation, or batch
the weights and observations in the same order.

## Getting up after a fall

Train each side separately. Use the same frozen balance weights throughout.
The following commands create a fresh run and compare two ways to start
the recovery on identical test seeds.

```sh
balance=runs/pushes/policy.npy
for side in front back; do
    uv run python -m sisyphus.train_rise "$side" "$balance" "runs/rise/$side.npy"
done
uv run python -m sisyphus.fit_landings runs/rise "$balance"
uv run python -m sisyphus.evaluate_rise runs/rise "$balance" --seed 13000 --fixed > runs/rise/fixed.csv
uv run python -m sisyphus.evaluate_rise runs/rise "$balance" --seed 13000 > runs/rise/landing.csv
```

[Recovery search](../sisyphus/train_rise.py) starts from 32 falls per side.
It samples a first motor target that makes the landed poses more consistent,
then holds it for 1.4 seconds. It branches into 512 simulated alternatives
every 140 ms, sampling joint targets and retaining candidates with different
heights and velocities. The simulator tests promising candidates with the
frozen balancer. The best plan across the training falls is saved as a
sequence of 50 Hz actions. No joint sequence or keyframes are supplied.

[Landing adaptation](../sisyphus/fit_landings.py) keeps those plans fixed.
For each side it collects 16 floor starts and 64 actual knockdowns. It tries
an extra half-second of random motor targets on unsolved starts and saves
one successful choice per covered state. [RisePolicy](../sisyphus/rise.py)
uses the nearest stored observation to choose whether and how to start
the motion. It only observes the body once. The rest of the recovery runs
open-loop. A new push during the rise can invalidate the plan.

[Evaluation](../sisyphus/evaluate_rise.py) tests both settled directions and
a separate knockdown set. For knockdowns the balancer receives a 100 ms
torso push of 75–110 N·s in either direction. At 3.5 seconds the recovery
starts if head height is below 45% of standing height. Torso pitch selects
the side. Skipped trials are excluded from the knockdown denominator.
A successful recovery reaches at least 95% height at transfer and passes
the stability test throughout the last second of four seconds of balance.
The simulation runs continuously across both switches. The fixed delay
is an evaluation protocol. The controller does not yet detect falls online.

## Closed-loop recovery from successful demonstrations

```sh
balance=runs/pushes/policy.npy
uv run python -m sisyphus.train_feedback runs/rise "$balance" runs/feedback --back-proposal 67
uv run python -m sisyphus.evaluate_feedback runs/rise "$balance" runs/feedback \
    --seed 30000 --impulses 0 4 8 16 > runs/feedback/knockdowns.csv
uv run python -m sisyphus.evaluate_feedback runs/rise "$balance" runs/feedback \
    --seed 30000 --sources front back --impulses 0 > runs/feedback/settled.csv
```

By default [training](../sisyphus/train_feedback.py) replays both saved motions.
The optional proposal seed reruns the original simulator search for a different
face-up motion. Seed 67 yielded a longer backward roll in development.
It showed better disturbance recovery than tracking the original face-up
motion, at the cost of more downhill travel. A different landing policy
or balancer can change which proposals succeed.

Training reconstructs 16 settled starts and 64 knockdowns per side. It
keeps trajectories that pass the existing height and four-second balance
test. At every step of each successful rise, it simulates 160 small variations
in body state and motor commands. Least squares fits a local model of the
change in state. Finite-horizon linear quadratic regulation (LQR) converts
the models into feedback gains that trade tracking accuracy against effort
spent correcting the recorded commands.

At runtime the old landing selector and settling commands still run once.
During the active rise, [RiseFeedback](../sisyphus/rise.py) reads the current
observation every 20 ms, finds the nearest successful state at the same
time step and corrects the nominal motor targets. Corrections shrink for
errors within the usual variation between demonstrations. The phase clock
advances at a fixed rate even if the body gets ahead or behind.

```python
# body is already down, side comes from fallen_side(body).
landing = RisePolicy(run / f"{side}.npz")
tracker = RiseFeedback(feedback / f"{side}.npz")
for action in landing.prefix(body.observe()):
    body.advance(action)
for t in range(len(tracker.actions)):
    body.advance(tracker.action(body.observe(), t))
# Resume the frozen balance controller on the live body.
```

[Paired evaluation](../sisyphus/evaluate_feedback.py) branches from the same
physical state after settling. The original controller runs the old motion,
replay runs the selected demonstration, and feedback runs that same
demonstration with corrections. A second 100 ms torso impulse has randomized
direction and timing during the active rise. Replay and feedback receive
identical pushes. The original motion may have a different duration, so
the sampled time scales with the available steps. No push information
enters the policy. Compare replay against feedback to isolate correction.

## Recovery from the current observation

[ReactiveRise](../sisyphus/reactive.py) takes the same 26 observations as
balance. Choose a policy once based on which way the body fell. At each
20 ms update it returns ten normalized motor targets or `None` to hand
control to balance. Each policy needs just its own trained file at runtime.

```python
from pathlib import Path
from sisyphus.reactive import ReactiveRise
from sisyphus.rise import fallen_side

side = fallen_side(body)
if side is not None:
    policy = ReactiveRise(Path("runs/reactive") / f"{side}.npz")
    for _ in range(round(6 / body.dt)):
        action = policy.action(body.observe())
        if action is None:
            balance.reset()
            break
        body.advance(action)
    else:
        raise TimeoutError("Recovery did not hand off within the evaluation budget")
```

[Training](../sisyphus/train_reactive.py) uses the existing landing selector
and feedback controllers as teachers. It collects examples during landing,
drops the ambiguous end of the stationary wait, and clusters successful
states at each step of the demonstrated rise. It converts local feedback
gains into the observation coordinates and averages the resulting motor
maps within each cluster. A separate output recognizes the handoff state.

At deployment, a linear classifier selects a local motor map from the
current observation. The classifier encodes proximity to the demonstrated
poses and velocities. The motor maps can be selected in any order, including
returning to one used earlier. The policy has no counter, history, explicit
retry instruction or reference playback. It can still follow the demonstrated
motion closely, and can stall in states poorly covered by training.

```sh
balance=runs/pushes/policy.npy
uv run python -m sisyphus.train_reactive runs/rise runs/feedback "$balance" runs/reactive
uv run python -m sisyphus.evaluate_reactive runs/rise runs/feedback runs/reactive "$balance" \
    --seed 50000 > runs/reactive/paired.csv
uv run python -m sisyphus.evaluate_reactive runs/rise runs/feedback runs/reactive "$balance" \
    --seed 50000 --sources front back > runs/reactive/floor.csv
```

[Evaluation](../sisyphus/evaluate_reactive.py) branches from identical MuJoCo
states. The full tests start at the actual landing or a settled floor start.
The partial tests sample a point 20–70% through the timed controller's
active rise after a knockdown. Both controllers resume from that point,
either immediately, with a 100 ms torso impulse of ±8 N·s, or after holding
the previous target for 80 ms while physics continues. The clock advances
during the hold. Only the baseline receives the step number. Both know the
original fall direction. Partial tests measure how well each policy can
take over from the teacher. They do not measure a second push on an entire
independently generated rise. A timeout after six seconds counts as failure.
The same height and four-second balance criteria apply after handoff.

## Reinforcement learning from the state-only controller

```sh
balance=runs/pushes/policy.npy
uv run python -m sisyphus.train_reinforce runs/reactive "$balance" runs/rl
uv run python -m sisyphus.evaluate_reinforce runs/reactive runs/rl "$balance" > runs/rl/paired.csv
```

[Training](../sisyphus/train_reinforce.py) starts each side from its existing
policy. The fixed classifier picks a local controller or hands off to
balance. A shared 27 × 10 matrix adjusts the motor response to local state
deviations and adds a bias. Its initial value is zero. Export folds the
changes into the motor weights, so the resulting checkpoints load with
`ReactiveRise` and need no extra inputs.

The only return is one for passing the existing recovery and balance test,
zero otherwise. The policy must reach at least 95% height at transfer and
stay stable throughout the last second of four seconds with the frozen
balancer. A six-second timeout fails. There is no action matching, motion
tracking or distance-to-demonstration term in the reward. Keeping the
classifier fixed still limits the possible changes in strategy.

Training uses parameter-exploring policy gradients. Twelve mirrored pairs
sample changes to the motor weights and share twelve trials per generation.
Their difference in success rates estimates the gradient. Trials start
from actual falls and intermediate states visited by the initial policy.
Every fifth landing is reserved for checkpoint selection. Each side saves
its best validation checkpoint, last checkpoint and validation history.
Validation reuses some initial-policy training landings. Use fresh test
seeds to measure transfer.

[Disturbances](../sisyphus/disturbances.py) include 2–11 N·s impacts lasting
40–140 ms, 5–20 N·s loads lasting 200–400 ms, two independently sampled
hits, and 40–140 ms of missed motor updates. Each force has a random
direction in the slope plane and acts on a randomly selected body part.
Training applies events shortly after the sampled start and ends them at
handoff. [Evaluation](../sisyphus/evaluate_reinforce.py) starts from full
knockdowns, pairs initial and trained agents on the same physical state
and event schedule, and lets scheduled events continue across handoff.

The [transfer scene](../sisyphus/transfer.py) restores the original 38 kg,
0.75 m radius boulder with planar translation, spin and contact properties.
It starts at rest uphill, with 5–65 cm of clearance from the fallen body.
Gravity and collisions determine subsequent motion. Ball coordinates are
excluded from recovery observations. The ball appears only in recovery evaluation, with no
synthetic pushes during that test. The CSV records first observed body
contact, peak height during recovery, handoff and sustained success.

## Repeated get-ups

[RecoveryLoop](../sisyphus/recovery.py) switches between the existing balance
and get-up controllers. A fall requires head height below 60% of standing
height for five samples. This includes falls arrested on elbows or knees.
A get-up requires 15 consecutive samples (0.30 s) with all three conditions
met at once.

- Head height is at least 95% of the standing reference.
- Torso angle is within 25 degrees of vertical.
- At least one foot is in contact with the floor.

The counter re-arms only after another fall. Hands, ball motion, uphill
progress and long-term balance do not affect the score. The frozen balancer
continues until the next fall.

The optional planner first previews the learned actor from the current state
in a private copy of the complete MuJoCo scene. If that fails, it samples
alternative motor targets every 140 ms, retaining candidates that differ in
pose and momentum. It verifies candidates against the same grounded standing
test, then executes the selected commands on the live body. If the measured
body state diverges from the prediction it selects again. Only the live
simulation counts. The planner uses no ball-specific rules, but it does
depend on the simulator knowing the full scene and its dynamics, including
any moving objects. Planning is synchronous and can pause a real-time viewer.
The existing policy weights are unchanged.

```sh
balance=runs/pushes/policy.npy
uv run python -m sisyphus.evaluate_recovery runs/rl "$balance" --standing \
    --seed 90000 --episodes 50 > runs/rl/standing.csv
uv run python -m sisyphus.evaluate_recovery runs/rl "$balance" > runs/rl/repeated.csv
uv run python -m sisyphus.evaluate_recovery runs/rl "$balance" --policy-only > runs/rl/actor.csv
```

[Evaluation](../sisyphus/evaluate_recovery.py) allows six seconds per get-up.
After a recovery it watches for another fall for five simulated seconds.
Each CSV row represents a detected fall. The second denominator includes
only actual second falls. Some falls happen without a new contact between
the previous rise and the fall, so contact flags are recorded separately.
Use `--falls` to change the number of cycles. The default starts with the
knockdown benchmark and releases the boulder once. With `--standing` the
character starts upright and the sphere starts at rest 0.25–2.5 m uphill
of the body surface. No further pushes, repositioning or resets occur.
