# Pushing from contact

Run these commands from the repository root. [Classic](#classic-push) drives both current baselines.


## Choosing a style

All five checkpoints share the same 35 inputs and ten servos. Each stores its own clock frequency.
Pass a style name or a checkpoint path to `PushController` or `evaluate_push`.

| Style | Checkpoint | Starting mass | Behaviour |
| --- | --- | ---: | --- |
| `classic` | [Classic push](../policies/push_classic.npz) | 38 kg | Staggered stance, deep dip and rise, both palms sharing the load |
| `braced` | [Braced push](../policies/push_braced.npz) | 50 kg | Lean forward with long arms and alternate short, low steps |
| `stoic` | [High push](../policies/push_stoic.npz) | 50 kg | Forward reach with the hands above the centre |
| `low` | [Low push](../policies/push_hands.npz) | 38 kg | Close to the rock, arms down |
| `thigh` | [Original paired push](../policies/push_thigh.npz) | 38 kg | Fast, asymmetric lunge with thigh contact |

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

## Classic push

The reference is the climb in clip 04. [Training](../sisyphus/train_classic.py)
uses [one averaged stride](../references/climb_stride.npy) from a replay of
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

## Braced push

[Training](../sisyphus/train_braced.py) starts from a forward bracing posture on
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

## High push and boulder mass

```sh
uv run python -m sisyphus.train_roll runs/stoic
uv run python -m sisyphus.evaluate_push stoic --mass 50 --audit --seed 571000
uv run python -m sisyphus.evaluate_push stoic --mass 50 --seconds 30 --seed 572000
```

[Training](../sisyphus/train_roll.py) starts from Low. It rewards uphill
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

## Low push

The [two-hand baseline](../policies/push_hands.npz) can be used immediately.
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

## Scene and earlier displacement experiments

This skill starts with both palms tangent to a stationary 38 kg sphere on
the same 9° incline. The [reset](../sisyphus/push.py) adjusts the starting arm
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

[Training](../sisyphus/train_push.py) compares 24 mirrored perturbation pairs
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
frequency and source filename. [Evaluation](../sisyphus/evaluate_push.py)
uses fresh seeds. `--blind` holds the nine boulder inputs at their reference
values without retraining. The CSV includes net displacement, displacement
in the second half, pelvis travel, falls and the fraction of control intervals
with combined palm force above 1 N. As in recovery, a fall means head height
below 60% of standing for at least 0.10 seconds. Simulation continues after
a fall. This test assumes initial contact and does not measure approach,
reacquisition from a distance or handoff after getting up.
