# Fast motor learning for SisyphusRL

**Recommendation.** Keep a small feedforward policy as the baseline. Train recovery separately from balance using fallen starting states.
Use time to the first repeatable, unassisted recovery on the original 9° slope
as the speed metric. A higher simulation rate can coexist with zero recoveries.

## The closest evidence comes from getting up

| Study | Finding | Implication for this project |
| --- | --- | --- |
| [Tao et al., Learning to Get Up](https://arxiv.org/abs/2205.00307) | The character discovered strategies with extra strength. The authors reduced strength progressively and later retimed the resulting motions. The process did not require motion capture. | Separate discovering a successful movement from making it slower or smoother. Extra strength changes the training physics, so keep it as a fallback. |
| [HoST, sections IV-C and V](https://arxiv.org/html/2502.08378v1) | Upward support began once the trunk was nearly vertical and faded as performance improved. Without the force curriculum, standing failed on every terrain except the platform in their ablation. The actor was an MLP with history. | Difficulty reaching useful intermediate states can dominate training. HoST also uses posture-specific choices, several critics and shaping. Its ablation supports the role of exploration within that system. |
| [Learning Getting-Up Policies for Real-World Humanoid Robots, section III-C](https://arxiv.org/html/2502.12152v1) | Early training simplified the starting conditions and relaxed regularization. A second stage made the discovered motion robust and deployable. | Try narrow recovery starts before randomizing every aspect at once. We can borrow this idea without adopting their reference tracking or separate roll-over objective. |

The distinction here is between **resisting a push** and **recovering after a
fall**. Our curriculum increases push magnitude according to standing success.
The policy can improve its entire training score by avoiding falls. Every
successful avoidance removes an opportunity to practice rising.

There is also a local incentive worth testing. Our score divides relative head
height by one plus squared pelvis speed and a squared term for rotation. A
stationary pose at half height scores 0.5. At 1 m/s pelvis speed, even full
height scores at most 0.5. A controller that must first dip, rotate or swing
can lose reward on the way to success. This is a hypothesis about our code.
It does not establish that the reward caused the failures.

## What memory buys

The controller already observes joint angles, velocities, pelvis height and
pitch. The moving body itself carries state over time. A feedforward controller
can issue different actions throughout a long movement as those inputs change.
A successful multi-step motion does not by itself require a recurrent network.

- [Heess et al., Memory-based control with recurrent neural networks](https://arxiv.org/abs/1512.04455) demonstrate the value of recurrence in partially observed control. Ask which missing information would change the correct action.
- [Li et al., bipedal locomotion on Cassie](https://arxiv.org/html/2401.16889v2) compared histories. Including recent actions alongside observations helped adaptation. Long history alone did not reliably beat short history. [HoST](https://arxiv.org/html/2502.08378v1) also found history useful in contact-rich conditions.

The current push is hidden during its 100 ms duration. A future boulder
adds changing contact loads and uncertain grip. A cheap memory baseline
would stack recent observations and previous motor targets. Five samples span
one push at 50 Hz. This window is a proposed starting point for our simulator.
Compare it with a gated recurrent unit using the same seeds and time budget.
A vanilla tanh RNN trained by population search cannot settle the question
of whether a trained GRU would help.

## What fast means on an M4 Pro

- [Mania et al., Simple random search](https://arxiv.org/abs/1803.07055) found competitive linear policies on MuJoCo locomotion benchmarks. Their augmented random search differs from our cross-entropy search. Keep a cheap baseline for balance.
- [Haarnoja et al., Soft Actor-Critic](https://arxiv.org/abs/1812.05905) motivate off-policy learning when samples are costly. Replay lets updates reuse scarce useful transitions. In this small CPU simulation, measure the extra cost of gradient updates too.
- [Seo et al., FastTD3](https://arxiv.org/abs/2505.22642) combine parallel simulation, large batches and a distributional critic. Their reported HumanoidBench times use an A100 GPU. They give no direct ranking for this Mac or this recovery task.

For a fair comparison, report elapsed seconds, simulator transitions, success
on unseen starts and the number of training seeds. Separate runs for timing
because simultaneous jobs compete for cores. Compare methods at equal wall
time and report when each reaches a predeclared recovery rate. If neither
reaches it, report both rates at timeout.

## An alternative curriculum for a dedicated recovery policy

[Florensa et al., Reverse Curriculum Generation](https://proceedings.mlr.press/v78/florensa17a.html)
sampled initial states near the boundary of what an agent could solve. They
tested navigation and manipulation. Applying this idea to our falls is an
extrapolation.

1. Save full simulator snapshots during actual loss of balance, including
   velocities. Include both fall directions. Split by rollout before sampling
   snapshots so neighboring frames cannot leak into evaluation.
2. Estimate recovery probability around each snapshot with small randomized
   disturbances. Identical replays of a deterministic controller tell us
   nothing about variability. Favor states with intermediate success and
   keep every recovery start below standing height.
3. Compare against starting fully down with the same MLP, optimizer, score,
   time budget and held-out trials. Keep the standing controller frozen. No prescribed joint sequence, contact ban or change
   to slope, strength or gravity.
4. Report upright disturbance rejection, recovery after a measured drop,
   and recovery from fully settled face-down and face-up starts separately.
   Confirm that the policy can recover in continuous rollouts without resets.
5. If intermediate states remain unsolved, test moving the stillness criterion
   to the final second while preserving the original evaluation. Change one
   factor at a time. If successful recoveries emerge but are rare, benchmark
   an off-policy learner with replay against the existing search.
