# SisyphusRL

A planar humanoid pushes a 38 kg stone up a 9° incline. Near the crest
the hill steepens, the stone rolls back and the climber loses his footing.

See the [milestone handover](HANDOVER.md) for the current limitations,
replay guide and proposed next experiment.

## Four falls and recoveries

Use Python 3.12, uv and FFmpeg with libx264. Run from this checkout.

```sh
uv run replay.py sequence
uv run replay.py sequence --debug-roll
```

The first command renders a 76-second continuous take at 1280 × 720.
The second adds a rotation marker for debugging. All modes hide the marker
by default. It affects rendering only.

[Sequence](sisyphus/sequence.py) starts with the loaded recovery below.
For each subsequent landing the planner adapts a different example from
[previous searches](policies/rise_examples.npz). The example rows hold ten
normalized motor targets and thirteen guide pose coordinates. The planner
scores the poses in simulation and tests whether Classic can take over.
The four recoveries begin at about 12, 31, 47 and 66 seconds.

This is a selected demonstration. Push cadence varies between 99.9% and
100.2% of Classic. On the third rollback the controller blends in the
low-hand policy before switching back to Classic after the rise. These
choices favour forward falls. Falling flat on his back still defeats this
recovery. There are no position resets or cuts between attempts.

## Replay the recovery under load

```sh
uv run replay.py loaded
```

This 26-second take uses the same face-down landing as the seed 0 cycle
below. The stone presses against him while he gets up. Classic takes
over again at 17.44 s. Both the climb and the recovery play at real speed.

[LoadedRise](sisyphus/loaded.py) uses a [previous successful search](policies/rise_front_guide.npz)
as a guide. Its blocks are motor targets sampled at 50 Hz. The planner
tries smoother variations over longer intervals, rewards sustained pressure
on the hands and checks that Classic can resume pushing. Head contact can
also occur. This is a selected open-loop recovery for one landing. It has
yet to be tested as a repeatable skill across different falls.

The replay writes `loaded.mp4` and `loaded.npz` in a new directory under
`runs/replays/`.

## Replay the continuous cycle

```sh
uv run replay.py cycle
uv run replay.py cycle --seed 0 --seconds 22
```

The first command renders 44 seconds with two recoveries. The second varies
the initial arm angles and gives a face-down landing on the first descent.
Each run creates a new directory in `runs/replays/` containing `cycle.mp4`
and `cycle.npz` with 50 Hz physics states, the initial stone coordinate and
the controller phase. The original `combined` mode still plays one descent.

[Cycle](sisyphus/cycle.py) keeps a single MuJoCo simulation running.
Near the bottom, body-ground grip increases as the pelvis travels through
a 90 cm band beginning at x = 0.4 m. This approximates a rough patch using
one friction value for the whole climber. His body catches the stone.
The stone retains its rolling contact and can keep moving as he rises.

Once the slide slows, the planner samples motor commands from the actual
landing. It screens possible handoffs in batches, then checks each promising
one in a private copy of the scene. Classic must stay up and advance the
stone over a metre in 3.5 seconds while following it uphill. The live body
executes the chosen recovery open loop, then Classic resumes feedback
control. Slip becomes possible again when the stone reaches x = 3 m.

The search takes wall time at each landing. It can find acrobatic rolls
or give up after four searches. A failed search raises an error and there
is no reset. These are candidate demonstrations for learning recovery
under load. The earlier get-up policy often gets pinned in this setting.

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

- **Body** — [humanoid.xml](sisyphus/humanoid.xml) specifies ten position
  servos, a freely rotating planar root and a 9° incline represented by tilted
  gravity. Each shin capsule ends 5 mm above the flat sole. The body collides
  with the plane and has no self-collision.
- **Motor interface** — [humanoid.py](sisyphus/humanoid.py) maps ten actions
  in [-1, 1] to the full servo ranges at 50 Hz. Zero selects each range's
  midpoint. Observations contain pelvis height, pitch as sine and cosine,
  ten joint angles and all thirteen velocities. Horizontal position is omitted.
- **Task** — [stand.py](sisyphus/stand.py) gives eight seconds per episode.
  `balance` perturbs the initial angular velocity. `front` and `back` simulate
  a fall and vary shoulder and knee targets before control begins. `mixed`
  samples the three uniformly. All starts use the same reward and horizon.
- **Reward** — Head height above the plane divided by head height in the
  upright reference pose, clipped to [0, 1]. A fall leaves the policy in
  control. Contacts and movement sequences have no special rules.
- **Evaluation** — [evaluate.py](sisyphus/evaluate.py) tests deterministic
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
episodes. Recovery sees the boulder only at evaluation. [Pushing](#pushing-from-contact)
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

[BalancePolicy](sisyphus/balance.py) maps the 26 observed state deviations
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

[Recovery search](sisyphus/train_rise.py) starts from 32 falls per side.
It samples a first motor target that makes the landed poses more consistent,
then holds it for 1.4 seconds. It branches into 512 simulated alternatives
every 140 ms, sampling joint targets and retaining candidates with different
heights and velocities. The simulator tests promising candidates with the
frozen balancer. The best plan across the training falls is saved as a
sequence of 50 Hz actions. No joint sequence or keyframes are supplied.

[Landing adaptation](sisyphus/fit_landings.py) keeps those plans fixed.
For each side it collects 16 floor starts and 64 actual knockdowns. It tries
an extra half-second of random motor targets on unsolved starts and saves
one successful choice per covered state. [RisePolicy](sisyphus/rise.py)
uses the nearest stored observation to choose whether and how to start
the motion. It only observes the body once. The rest of the recovery runs
open-loop. A new push during the rise can invalidate the plan.

[Evaluation](sisyphus/evaluate_rise.py) tests both settled directions and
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

By default [training](sisyphus/train_feedback.py) replays both saved motions.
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
During the active rise, [RiseFeedback](sisyphus/rise.py) reads the current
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

[Paired evaluation](sisyphus/evaluate_feedback.py) branches from the same
physical state after settling. The original controller runs the old motion,
replay runs the selected demonstration, and feedback runs that same
demonstration with corrections. A second 100 ms torso impulse has randomized
direction and timing during the active rise. Replay and feedback receive
identical pushes. The original motion may have a different duration, so
the sampled time scales with the available steps. No push information
enters the policy. Compare replay against feedback to isolate correction.

## Recovery from the current observation

[ReactiveRise](sisyphus/reactive.py) takes the same 26 observations as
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

[Training](sisyphus/train_reactive.py) uses the existing landing selector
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

[Evaluation](sisyphus/evaluate_reactive.py) branches from identical MuJoCo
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

[Training](sisyphus/train_reinforce.py) starts each side from its existing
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

[Disturbances](sisyphus/disturbances.py) include 2–11 N·s impacts lasting
40–140 ms, 5–20 N·s loads lasting 200–400 ms, two independently sampled
hits, and 40–140 ms of missed motor updates. Each force has a random
direction in the slope plane and acts on a randomly selected body part.
Training applies events shortly after the sampled start and ends them at
handoff. [Evaluation](sisyphus/evaluate_reinforce.py) starts from full
knockdowns, pairs initial and trained agents on the same physical state
and event schedule, and lets scheduled events continue across handoff.

The [transfer scene](sisyphus/transfer.py) restores the original 38 kg,
0.75 m radius boulder with planar translation, spin and contact properties.
It starts at rest uphill, with 5–65 cm of clearance from the fallen body.
Gravity and collisions determine subsequent motion. Ball coordinates are
excluded from recovery observations. The ball appears only in recovery evaluation, with no
synthetic pushes during that test. The CSV records first observed body
contact, peak height during recovery, handoff and sustained success.

## Repeated get-ups

[RecoveryLoop](sisyphus/recovery.py) switches between the existing balance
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

[Evaluation](sisyphus/evaluate_recovery.py) allows six seconds per get-up.
After a recovery it watches for another fall for five simulated seconds.
Each CSV row represents a detected fall. The second denominator includes
only actual second falls. Some falls happen without a new contact between
the previous rise and the fall, so contact flags are recorded separately.
Use `--falls` to change the number of cycles. The default starts with the
knockdown benchmark and releases the boulder once. With `--standing` the
character starts upright and the sphere starts at rest 0.25–2.5 m uphill
of the body surface. No further pushes, repositioning or resets occur.

## Pushing from contact

### Choosing a style

All five checkpoints share the same 35 inputs and ten servos. Each stores its own clock frequency.
Pass a style name or a checkpoint path to `PushController` or `evaluate_push`.

| Style | Checkpoint | Starting mass | Behaviour |
| --- | --- | ---: | --- |
| `classic` | [Classic push](policies/push_classic.npz) | 38 kg | Staggered stance, deep dip and rise, both palms sharing the load |
| `braced` | [Braced push](policies/push_braced.npz) | 50 kg | Lean forward with long arms and alternate short, low steps |
| `stoic` | [High push](policies/push_stoic.npz) | 50 kg | Forward reach with the hands above the centre |
| `low` | [Low push](policies/push_hands.npz) | 38 kg | Close to the rock, arms down |
| `thigh` | [Original paired push](policies/push_thigh.npz) | 38 kg | Fast, asymmetric lunge with thigh contact |

```python
from sisyphus.push import PushController, push_body

body = push_body(mass=50)
controller = PushController(body, "braced")
for _ in range(600):
    controller.step()
```

Choose the style at skill entry for reliable behaviour. Calling
`controller.select("low")` changes the weights immediately and preserves the
scene, elapsed time and previous palm loads. Changing clock frequency can change the phase.
Mid-stride transitions are experimental. The following tests predate Braced.
In 32 disturbed 38 kg trials per direction with an abrupt change at four
seconds, switching from Stoic to Low or Thigh worked in all 32 each.
Switching into Stoic succeeded from Low in 6 and from Thigh in 0. Success
required no fall and net uphill travel over the final five seconds of ten.

### Classic push

The reference is the climb in clip 04. [Training](sisyphus/train_classic.py)
uses [one averaged stride](references/climb_stride.npy) from a replay of
the old frozen climber. It keeps the asymmetric leg motion and uses the
loaded right arm as the example for both arms. Ridge regression initializes
the policy. Simulation search then refines the motion, palm contact and
response to perturbations. At inference the controller uses the live
observations and a 1.04 s clock. It does not read the stride file.

To recover the training data from the old checkout, create
`SisyphusEnv(climb_ckpt="runs/doomed_v2/ckpt_1998848.pt")`, reset with
seed 0, and step with zero residual actions while the frozen climber is
in control. Record `np.r_[env.data.qpos, env.data.qvel, env.data.ctrl]`
after each step. The file is `records[93:301].reshape(4, 52, 42).mean(axis=0)`
for a NumPy array of those records. These are simulator samples, not
poses estimated from the footage.

```sh
uv run python -m sisyphus.train_classic runs/classic
uv run python -m sisyphus.evaluate_push classic --audit --level 0 --episodes 1
uv run python -m sisyphus.evaluate_push classic --audit --level .5 --seed 780000
uv run python -m sisyphus.evaluate_push classic --audit --level 1 --seed 780000
```

At 38 kg on the 9° incline the undisturbed trial covered 6.58 m in 12 s.
The two palms contributed 397 N·s each. They briefly unload together
during the stride. Both exerted over 1 N uphill on 56% of the 2 ms
physics samples. In 12 s trials the policy continued uphill without
falling in 98/100 at half disturbance and 84/100 at full disturbance.
The level scales both starting arm offsets and velocity jolts.

### Braced push

[Training](sisyphus/train_braced.py) starts from a forward bracing posture on
the 9° incline with a 50 kg sphere. Its initial shoulder feedback compensates
for changes in body pitch and height. The search explores larger changes in
leg control than in arm control. It rewards joint progress and palm pressure
while leaning into the sphere with nearly straight elbows. There are no foot
targets or scripted steps. The left and right sides use the same feedback
with the inputs mirrored and the 0.95 Hz clock shifted by half a cycle.
The saved checkpoint expands this into the standard ten motor outputs.

```sh
uv run python -m sisyphus.train_braced runs/brace
uv run python -m sisyphus.evaluate_push braced --mass 50 --audit --seed 630000
uv run python -m sisyphus.evaluate_push braced --mass 50 --audit --seed 640000 --seconds 30
```

In the two sets of 100 trials, Braced continued uphill without falling in
99 trials each. It starts with the usual bent arms in contact and extends
them once the policy takes over. The earlier `stoic` weights are unchanged.

For runs longer than one second the gait diagnostics skip the first
second. Lean is measured from gravity vertical, positive uphill. Elbow
bend is the absolute hinge angle. Sole clearance is the lowest corner of
each foot box above the incline. The audit reports its 95th percentile
and the fraction of control frames with both soles over 3 mm clear.

### High push and boulder mass

```sh
uv run python -m sisyphus.train_roll runs/stoic
uv run python -m sisyphus.evaluate_push stoic --mass 50 --audit --seed 571000
uv run python -m sisyphus.evaluate_push stoic --mass 50 --seconds 30 --seed 572000
```

[Training](sisyphus/train_roll.py) starts from Low. It rewards uphill
progress while the palms carry load in a broad region above the centre,
then adds a preference for a forward reach. The gait and joint angles are
learned. Later stages introduce heavier spheres and pair light and heavy
trials for each parameter change. Mass is absent from the observation.
The same weights run at every mass. MuJoCo computes the inertia from the
chosen mass at fixed radius. The default remains 38 kg.

On 100 paired 12-second trials per mass, Stoic advanced without falling
and continued uphill in the second half in 96 trials at 38 kg, 99 at 50 kg,
93 at 60 kg and none at 76 kg. Mean travel including failures was 7.59,
6.31, 3.92 and −1.38 m respectively. A separate 30-second test at 50 kg
gave 98 successes in 100 trials with mean travel of 16.66 m.

The evaluator weights palm height relative to the centre, forward reach
from the shoulder and the share above centre by uphill palm load. It
estimates `slip_m` by integrating the absolute difference between uphill
speed and radius times angular speed at 50 Hz. This measures departure
from pure rolling, including any flight. `rollback_m` integrates downhill
speed. A trial can include brief rollback and still end uphill.

### Low push

The [two-hand baseline](policies/push_hands.npz) can be used immediately.
The skill starts at contact. Calling `enter()` resets its phase and force
history without moving either the character or the rock.

```python
from sisyphus.push import PushController, push_body

body = push_body()
controller = PushController(body, "policies/push_hands.npz")
for _ in range(600):
    controller.step()
```

```sh
uv run python -m sisyphus.evaluate_push policies/push_hands.npz --audit --seed 322000
uv run python -m sisyphus.evaluate_push policies/push_hands.npz --audit --seed 321000 --seconds 30
uv run python -m sisyphus.train_push runs/two_hands --hands --frequency 1.65 --seed 13
```

The hand objective scores progress of the pair and sustained uphill force
from each palm. Each palm earns full load credit at half the downhill weight
of the sphere, about 29 N. Extra force in one interval cannot replace missing
contact in another. Stationary bracing earns no progress credit. After warmup,
the score also depends on the fraction of uphill impulse transmitted by
the palms. A precision phase increases its weight while reducing the benefit
of speed. Each of these refinements selects a checkpoint on separate
validation trials. The final phase compares each parameter perturbation
on three different disturbed starts and saves the final weights.

With `--audit`, evaluation integrates positive uphill force on the boulder
from each body part every 2 ms, excluding the floor. The `*_ns` columns
are impulses in N·s. `palm_share` is the palms' fraction of total uphill
impulse and `both_fraction` measures simultaneous uphill force above 1 N
per palm. Only the two palm sensors go to the policy. There are no rules
about where to put the hands or how to move the legs.

On the two sets of 100 trials above, this checkpoint sustained progress
without falling in 100 twelve-second trials and 99 thirty-second trials.
Mean boulder travel was 9.14 m and 23.69 m. Mean palm share was 95.8% and
91.8%. Other parts can still contact the rock, especially the head.

### Scene and earlier displacement experiments

This skill starts with both palms tangent to a stationary 38 kg sphere on
the same 9° incline. The [reset](sisyphus/push.py) adjusts the starting arm
angles and solves for the ball position. There are no constraints on contact
after release. The policy runs alone, with no recovery controller or planner.

The policy receives the 26 body inputs plus nine boulder inputs. These are
the relative position and velocity of the center with respect to the pelvis,
angular velocity, and each palm's mean uphill and normal-to-slope force on the
sphere over the preceding 20 ms. Adding a constant to the uphill coordinates
does not change the observation. Each input is centered at the reference
start and scaled through tanh. An optional sine/cosine pair provides a
rhythm measured from skill entry. All ten motor outputs learn their own
weights from scratch. Zero weights hold the nominal starting joint targets.

```sh
uv run python -m sisyphus.train_push runs/push --paired --frequency 1.65
uv run python -m sisyphus.evaluate_push runs/push/policy.npz > runs/push/eval.csv
uv run python -m sisyphus.evaluate_push runs/push/policy.npz --blind > runs/push/blind.csv
uv run python -m sisyphus.evaluate_push runs/push/policy.npz --level 0 --episodes 1
uv run python -m sisyphus.evaluate_push runs/push/policy.npz --seconds 30 --seed 140000
```

[Training](sisyphus/train_push.py) compares 24 mirrored perturbation pairs
on a shared trial per generation. The default objective is signed uphill
displacement of the ball. With `--paired`, the score in meters is the smaller
of ball and pelvis displacement, plus final head height minus standing height.
A throw scores only as far as the body follows. Height is measured at the
end of the episode. No part of the score requires a particular contact, gait
or sequence. Omit `--frequency` to remove the clock.

Trials grow from 1 to 10 seconds. At full disturbance, both shoulders vary
together by up to 0.12 rad and both elbows by up to 0.10 rad at reset. At
roughly 1.3-second intervals, random changes to the root's uphill, slope-normal
and angular velocities reach ±0.4 m/s, ±0.15 m/s and ±0.55 rad/s respectively.
The sphere moves only through gravity and collisions.

When ranking checkpoints, selection weights a nominal 12-second trial at 25% and the mean
of 16 disturbed trials at 75%. `policy.npz` stores the winning weights,
frequency and source filename. [Evaluation](sisyphus/evaluate_push.py)
uses fresh seeds. `--blind` holds the nine boulder inputs at their reference
values without retraining. The CSV includes net displacement, displacement
in the second half, pelvis travel, falls and the fraction of control intervals
with combined palm force above 1 N. As in recovery, a fall means head height
below 60% of standing for at least 0.10 seconds. Simulation continues after
a fall. This test assumes initial contact and does not measure approach,
reacquisition from a distance or handoff after getting up.

## Reversing the climb

### Saved modes

Run `uv run replay.py` from this checkout to regenerate **Normal** (A),
**Fatigue** (B) and **Divine** (D). Select any subset by name.

```sh
uv run replay.py divine
uv run replay.py normal fatigue
uv run replay.py slip combined
```

The [replay script](replay.py) pins its Python dependencies and requires
FFmpeg with libx264 on the system path. It runs the Classic policy from the
original contact pose without training or randomization. Each invocation
creates a fresh folder under `runs/replays/` with a 25 fps MP4 and 50 Hz
NumPy trace for each mode. Use `--out PATH` to choose a new directory.
The same names work with `Attempt("divine")` and `simulate("divine")`
in `sisyphus.reversals`.

Keep Fatigue for the way the body visibly gives out. Divine puts the
cause of failure outside the climber. Both are useful even though they
do not deliver a shared descent. For that, use `slip` (G) or `combined` (H).

### Future idea · the mountain gives way

Revisit F as a catastrophe on a biblical scale. A fracture could race
down the slope until a whole section of the mountain breaks loose,
carrying both figures downhill. Keep the spare side view so the change
in the mountain's silhouette tells the story. The single sinking slab
remains a prototype. The off-centre weight in C was hard to see.

### Original eight experiments

[Reversal experiments](sisyphus/reversals.py) run the saved Classic controller
continuously on the 9° incline with a 38 kg stone. The controller keeps trying
to push after it falls. No reset, recovery skill or bottom stop is active.

```sh
uv run python -m sisyphus.reversals runs/reversal_demo --trials 24
```

Choose a new output directory. Each 12.4 s attempt saves the starting boulder
coordinate and a 50 Hz trace of time, positions, velocities and any moving
terrain coordinates. Distances are projected onto the initial incline.

| Clip | What changes |
| --- | --- |
| A | Unmodified climb |
| B | Torque limits decline with positive actuator work, reaching a 6% floor under a 1,200 J budget |
| C | The centre of mass begins 4 cm downhill from the sphere centre and rotates with the stone |
| D | After 3.6 m an external force on the sphere ramps up to 190 N downhill, then fades out |
| E | Three 48 cm strips steepen the hill to 17.4° before a horizontal crest |
| F | A one-metre section sinks 32 cm when a foot advances past its trigger |
| G | Ground grip falls from 1.5 to 0.15 as the stone advances from 3 to 4.2 m |
| H | Same hill as E. After 8 cm of rollback, grip drops to 0.18 over the next 25 cm |

In G and H grip stays low for the rest of the attempt. The stone keeps
its own floor friction. The work budget, falling slab, external force and
traction changes are experimental rules. No scenario dictates a fall or
sets the speed of the boulder.

The optional trials vary the starting shoulders and elbows using matching
seeds. They allow 16 s for the stone to cross its starting coordinate
downhill. A joint return means the pelvis is also back at or below its
starting coordinate and still downhill of the stone at that instant.
It does not require continuous contact or a successful recovery.
