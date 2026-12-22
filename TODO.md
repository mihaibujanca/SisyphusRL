# SisyphusRL TODO

Keep open questions here. The [handover](HANDOVER.md) describes the
transition to higher-level experiments. The [README](README.md) introduces
the project and the reference replays.

## High-level policy ideas

Hold the hill, goal and rewards fixed. Can a viewer distinguish the
following variations from the movement alone?

- [ ] **Memory.** Compare remembering every fall with remembering just
  the last ascent. Try letting [good and bad surprises](docs/early-experiments.md#what-would-he-learn-on-the-way-down)
  influence the next attempt for different lengths of time.
- [ ] **Mood.** Let recent outcomes bias his expectations. Does his
  confidence settle or swing between optimism and pessimism?
- [ ] **Anticipation.** Does he brace differently if he knows when the
  stone will roll back? What if he's very confident in a poor estimate?
- [ ] **Compulsion.** Once he knows the summit is out of reach, compare
  a Sisyphus who must keep trying with one who can stop.

- [ ] **Would muscle fatigue lead him to use the boulder as a backrest?**
  Let him choose when to rest and when to push again. Compare the same
  climbs with fatigue off, with the original cumulative fatigue, and with
  strength that recovers during rest. Does he learn to prop himself against
  the stone without a prescribed pose or a reward for leaning on it?

## Aesthetics to revisit

- [ ] Can a viewer recognize the same character across different landings?
  Compare whole attempts without labels. Keep the [stride comparison](docs/expression.md#can-you-still-tell-them-apart-when-the-landing-changes)
  as a check on how much the starting pose can change the reading.

- [ ] **How long should the climb feel?** The 50 kg stone makes the effort
  convincing, but the climb may feel slow to a viewer. Watch several cycles
  before choosing the final pace. Keep the contrast between a long ascent,
  an almost successful finish and a much faster return.
- [ ] **When does he start fighting back?** Compare the current placid fall
  with a version where he fights to keep pushing as the stone turns, and
  one where he struggles on the way down. Does the effort disappear until
  he starts getting up, or carry through the fall into the next climb?
- [ ] **How much should the recoveries vary?** Preserve what works at 50 kg.
  Sometimes he rolls, sometimes he rises slowly under the stone, sometimes
  he sinks back onto his knees. See how that mix feels over several falls
  in the serious version.
- [ ] **What stops them at the bottom?** Revisit how the rough patch catches
  him and he catches the stone. Keep the shared descent in the spare 2D view.

## Other versions to keep

- [ ] Revisit [the mountain giving way](docs/replays.md#future-idea--the-mountain-gives-way)
  on a biblical scale. The sinking slab barely registers. Try a fracture
  racing downhill and changing the silhouette of the whole slope.
- [ ] Compare [Fatigue and Divine](docs/replays.md#saved-modes) again once the loop
  works reliably. Keep Normal as the reference, Slip as an alternative and
  Combined as the current shared descent.
- [ ] Revisit the absurd, funny version where the stone keeps knocking him
  down. Keep the thigh push and acrobatic recoveries available for it.
- [x] [Compare switching during a climb with choosing before recovery](docs/motor-inventory.md).
- [ ] Explore whether one policy can express the different gaits on request.

## Skills and evaluation

- [x] [Resume Classic](docs/pause.md#resuming-classic) after the original pause.
  Keep both endings available via `uv run replay.py pause resume`.
- [ ] Test how to choose a pause during repeated climbs. Track the cost of
  previewing a restart and timings where neither transition works (5.6 s).

- [x] [Score getting up separately from sustained pushing](docs/evaluation.md#getting-up-and-continuing-at-any-pace).
  At 50 kg, 37 of 61 successful returns initially lost ground.
- [x] Detect falls below the steep section so he can try again even when
  the rollback trigger never fired.
- [x] Make [guided recovery](docs/audit.md) independent of turns completed
  before the landing. Retest the same front pose with pitch shifted by ±2π.
- [x] Find a [second way up from his back](docs/evaluation.md#style-and-exploration)
  and compare it with a roll from the same landing.
- [ ] Make a restrained rise more widely available. Check how often he can
  keep contact and avoid a long downhill scramble on new landings.
- [ ] Learn to recover from varied landings using feedback. Test whether he
  can get back into position, regain hand contact and resume Classic.
- [x] [Expose the landing as a decision point](docs/motor.md). Choose
  the gait before planning. Return live outcomes and planner cost.
- [ ] Compare higher-level choices with always choosing Braced or always
  choosing Stoic. Include retries, missed decisions and failures.

## Clips worth keeping

Local files in `~/Projects/SisyphusRL/videos/`. The videos live outside Git.

| What to watch | File |
| --- | --- |
| Hand on head, then resumes Classic | `28_resume_classic.mp4` |
| Same pause 80 ms apart | `27_pause_80ms.mp4` |
| Four pause times on the original climb | `27_pause_timing.mp4` |
| Hand on head, then failed Classic restart | `26_pause_50kg.mp4` |
| Same pause, blended Thigh restart | `26_pause_thigh_50kg.mp4` |
| Same roll and push, two intensities, A/B cut | `23_expression_blind.mp4` |
| Same contrast with labels and segment times | `23_expression_paired.mp4` |
| Continuous low and high intensity takes | `23_expression_restrained.mp4`, `23_expression_frantic.mp4` |
| Direct rise and roll on two matched back landings | `22_roll_vs_direct.mp4` |
| Four falls with 30% exploration and a preference for direct rises | `22_mixed_50kg.mp4` |
| Same landing, different recovery searches at 50 kg | `21_matched_recoveries.mp4` |
| Seed 118 falls early, recovers and climbs | `21_early_fall.mp4` |
| Four forward falls at 11° with the 38 kg stone | `20_38kg_11deg.mp4` |
| Comparing 9.5°, 10°, 11° and 12° at 38 kg | `20_38kg_slopes.mp4` |
| Downhill force comparison at 10° | `20_load_swap.mp4` |
| Four uncurated 50 kg recoveries with no speed requirement | `18_50kg_four_climbs.mp4` |
| Two rises from the same back landing | `18_50kg_same_landing.mp4` |
| A forward landing where the guided recovery works better | `18_50kg_front.mp4` |
| Pace from the same opening pose | `17_38_vs_50.mp4` |
| Slow rise under load | `17_50kg_loaded.mp4` |
| Kneeling recovery and another fall below the steep section | `17_50kg_recovery.mp4` |
| Three recoveries in one continuous run | `17_50kg_unrestricted.mp4` |
| Successful push rejected by the time limit | `17_50kg_rejected_plan.mp4` |
| Four selected recoveries at 38 kg | `15_combined_sequence.mp4` |
| Absurdity and sympathy | `05_recover_v9_kicks_caption.mp4` |
| Thigh push | `06_thigh_push.mp4` |
