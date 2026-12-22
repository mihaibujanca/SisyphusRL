# Why the sim behaves the way it does

These notes describe the scripted controller and the fixed slippery strip
in `3081f74`. Later versions changed how the hill loses grip. See
[the early experiments](docs/early-experiments.md) for the two films,
the reward predictions and instructions for replaying that version.

Slope frame: flat floor + gravity tilted 9° (`gravity="-1.535 0 -9.690"`, uphill = +x).
Physically identical to an inclined plane; controller math is rotation-free and the
post-summit reset is an exact symmetry operation. Biped ~53 kg, boulder r=0.75 m.

## Force budget (what sets the boulder mass)

- Gravity pull on the boulder along the slope: `m·g·sin9° = 1.535·m` N.
- The biped delivers push force as a strut: feet planted behind the pelvis, hands on
  the boulder. Moment balance about the foot CoP: `F ≈ W·(x_CoM − x_CoP)/z_hand`.
  With W=513 N, z_hand=0.85 and the reachable CoM offsets, measured max ≈ 75–88 N.
- Palm drag (see grip lock) costs `μ_palm·F`; uphill transmission is
  `n_x = sqrt(R² − (z_hand − R)²)/R ≈ 0.99`.
- Breakaway force: `F ≥ 1.535·m / (n_x − μ_palm)`. Boulder mass 38 kg → ~64 N,
  i.e. ~80% of max deliverable force (engineering margin).
- Measured hold equilibrium in sim: 58.6 N vs 58.8 N predicted. The physics is honest.

## Grip lock (why the palms are low-friction)

Every contact normal on a sphere passes through its center, so pushing anywhere
yields at most a few N·m of net rolling drive. For the ball to roll, its surface
must slide past the static palms; palm friction μ=1.2 resists that with up to
~100 N·m. A gripped sphere is torque-locked — the harder the push, the harder the
brake. Explicit `<contact><pair>` entries give palm/forearm/shin–ball contacts
μ=0.08 (smooth boulder). The ball moved for the first time the moment this changed.

## Contact creep (why cone="elliptic" impratio="10")

MuJoCo's regularized friction allows slow tangential creep under sustained load even
far inside the friction cone. The whole biped slid downhill at ~7 mm/s with foot
friction demand at 10% of capacity. Elliptic cones + impratio=10 stiffen the
tangential constraint; feet have been static since.

## Push-above-center (why hand_z > ball center)

Contact above center presses the ball down (anti ride-over); below center lifts it
toward the hands. z_hand=0.85 on the r=0.75 ball trades a small loss of lever for
anti-ride-over margin.

## Controller architecture (controller.py)

- One scalar u ∈ [0,1] from a PI loop on measured hand force drives lean angle,
  stance offset (feet trail the pelvis), and crouch (lower pelvis frees horizontal
  leg reach — leg length is the binding constraint at high force).
- Feet are world-anchored; stance legs servo the pelvis toward
  `anchors_mid − foot_mid(u)`. Steps are event-driven shuffles (0.12 m), triggered
  by arm extension (the ball pulled ahead) and stagger restoration — never by time.
- Torso pitch (unactuated root) is stabilized by clamped hip-target offsets
  (PD reaction torque on the torso), stance legs only.
- Sign convention trap: root_pitch is about +y, limb hinges about −y, so a limb's
  world angle is (joint sum) − pitch. MJCF parses angles as DEGREES unless
  `<compiler angle="radian"/>` is set.

## The slick band & the unreachable summit (phase 2: the doom)

The summit flag is at x = 7.9. A floor strip from x = 5.9 has friction 0.05 with
`priority=2` (its friction wins over the feet's 1.5): nothing can stand and push
above 5.9. The doom lives in the physics, not in controller targets — a learned
policy's residuals cannot cheat it.

Reach bound: feet at 5.9, torso at ~6.16 (stance offset), hands at most
`reach_d = 1.75` ahead of the torso → max ball-center contact ≈ 7.9 at zero
force. Throw bound: max sustained pace ~0.45 m/s, launch bursts ~1 m/s from
ball ≈ 7.0; ballistic deceleration on the slope is `g·sin9° / (1 + 2/5)` ≈
1.1 m/s², so a 1 m/s launch coasts +0.45 m → ~7.5 m. Both bounds fall short
of 7.9. Measured policy maximum: 7.65 m.

Slippage hysteresis (controller): grip latches OFF when the ball crosses 6.0
and only relatches ON below 4.0 (`slip_rate` 3/s — sudden both ways). The slip
gates the press scalar, the baseline lean (lean0 alone holds ~40 N through the
strut geometry), and the hand targets (the arm position-servos are stiff enough
to hold the 58.6 N ball at zero command, so "weak grip" must mean hovering at
the surface, not pressing in). The latch forces the full descent: no pinned
equilibrium mid-slope between 4.0 and 6.0.

Fatigue is texture, not doom: stamina drains at 0.02/s under full press and
recovers at rest, gating the same scalar pathway. The biped meets the rollback
strong; exhaustion only decides how the LATER attempts look.

## The chock (the foot of the hill)

The world is an infinite slope — without a rest point, a boulder that outruns
the biped accelerates forever and the cycle can never re-arm. A stone chock at
x ≈ 0.24 (ball rests at ~1.05, clear below the spawn) collides with the ball
ONLY (explicit contact pair, masks off) so the gait never trips on it. The
myth needs the boulder to rest at the bottom; the deleted summit-teleport had
been quietly providing that service.

## Ratchet reward (why he doesn't quit)

Dense `4·ball_vx` refunds the rollback: over a full cycle it nets ~0, so the
optimal policy refuses the task and farms the alive bonus. The ratchet pays
`8·max(0, ball_x − hwm)/dt` only for NEW per-attempt high-water marks: the
climb pays once, the fall is never refunded, and a new attempt (boulder ≥1 m
below the hwm, at rest) re-arms `hwm` low so the next climb pays fresh. The
50.0 summit bonus stays on the books — by construction never paid; it exists
so the value function can hope for it.

## RECOVER = escort, not wall (rollback survival)

A rigid brace absorbing a returning 38 kg boulder takes its momentum as an
impulse at hand height — a guaranteed backward-toppling couple. RECOVER
instead rides back while braking: the pelvis target recedes with the ball
(doomed: at least a deliberate 0.25 m/s walk-away — matching a static ball is
a lean-on deadlock that pins it; strong: 0.6× the ball's speed, converging to
a hold), bounded by a symmetric ±0.10 m yield band so the leg servo never
leads the body into a couple in either direction. Retreat steps mirror the
forward drift triggers; the front foot evades the ball's surface with top
priority; hands release when the backward lean is lost.

## Known limitation

The scripted base still falls in low-stamina slick-zone rollbacks (the escort
backpedal tops out below free-roll speed). Graceful eternal cycling is the
fine-tuned policy's job (`train_ppo.py --init-from`), not the scripted base's;
the smoke tests pin what the base guarantees: the trudge, the doom, and the
no-refund ratchet.
