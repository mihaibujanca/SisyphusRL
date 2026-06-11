# Why the sim behaves the way it does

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

## Known limitation

The press→step→press trudge advances in bursts (~0.6 m/45 s) and can stall at the
hold equilibrium with arms extended. The scripted controller is the stable baseline;
the residual PPO layer (train_ppo.py) is the intended fix for cadence.
