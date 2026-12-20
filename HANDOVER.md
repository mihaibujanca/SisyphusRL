# Four recoveries on the hill

**Milestone** `milestone-four-recoveries` on `codex/motor-skills` in
[mihaibujanca/SisyphusRL](https://github.com/mihaibujanca/SisyphusRL).
The old local `main` checkout contains the earlier project. Check the branch
before editing. Start new experiments from this milestone.

## First ten minutes

Use Python 3.12, uv and FFmpeg with libx264. From the repository root run

```sh
git status -sb
uv run --locked pytest -q
uv run replay.py sequence
```

Open the printed MP4 path. The file beside it is a 50 Hz NumPy trace with
`frames` (time, 16 positions, 16 velocities), `phase` and `start`. The replay
uses its own pinned dependencies and the small assets in `policies/`. It
needs no training runs. Fresh renders go under `runs/replays/`. Videos and
training outputs are ignored by Git.

| Command | What to look for |
| --- | --- |
| `uv run replay.py sequence` | 76 seconds, four falls, four recoveries, fifth ascent underway |
| `uv run replay.py loaded` | The slower first recovery in isolation, the main reference for tone |
| `uv run replay.py cycle --seed 0 --seconds 22` | The earlier, quicker face-down recovery |
| `uv run replay.py cycle` | The acrobatic backward roll, worth preserving as a separate style |

Add `--debug-roll` to see the stone's rotation marker. Keep it off for
external showings. The original renders on Mihai's Mac are in
`~/Projects/SisyphusRL/videos/`, including `15_combined_sequence.mp4`,
`15_recoveries_comparison.mp4` and `14_combined_loaded_clean.mp4`.

## What to preserve

Keep the spare 2D view, the effort and pace of Classic, and the sense of
almost succeeding. The 38 kg stone and the climber come down together.
Variation should be visible in the struggle to rise. The third recovery,
where he sinks back down before getting up, is particularly useful. Keep
the funny and acrobatic variants available separately. The push checkpoint
called `stoic` is a different experiment. **Classic** drives this demo.

| Recovery starts | Time to resume Classic | Stone progress in the following 3.5 s |
| --- | --- | --- |
| 12.40 s | 5.04 s | 1.46 m |
| 30.92 s | 2.60 s | 1.69 m |
| 47.08 s | 4.16 s | 1.24 m |
| 65.88 s | 3.80 s | 1.33 m |

## Where the selection happens

- [Combined](sisyphus/reversals.py) steepens the 9° incline near the crest.
  After 8 cm of rollback, body-ground traction drops over the next 25 cm.
- [Cycle](sisyphus/cycle.py) restores grip near the bottom based on pelvis
  position. His body catches the freely rolling stone. The same live scene
  continues through each handoff, with no position resets.
- [LoadedRise](sisyphus/loaded.py) searches from the actual landing, using
  motor targets and poses from successful examples. It rewards sustained
  palm load and verifies the handoff in a private simulation. The chosen
  recovery runs open loop. [Classic](sisyphus/push.py) resumes feedback
  control afterward.
- [Sequence](sisyphus/sequence.py) picks guides and search seeds by fall
  number. Cadence varies from 99.9% to 100.2% of Classic. On the third
  rollback the controller blends in 80% low-hand weights. These choices
  favour forward landings. The preset ends after four recoveries.
  [The regression test](tests/test_sequence.py) checks this particular run.

The main failure is a flat-on-back landing under the stone. The slower
front recovery cannot reliably handle it. Four successes in a selected
take give no estimate of success on unseen falls.

## Suggested next experiment

**Measure which landings can lead back to a real push.** Keep the demo
as a visual regression test and build a separate evaluation harness.

1. Reproduce the first loaded recovery, then leave Classic at its original
   cadence on the second climb. In the first uncurated run he landed on
   his back around 31 s. Save that failure alongside the four successes.
   Capture the full simulation state, friction, controller clock and hand
   loads at the landing. The render trace alone omits solver state.
2. Collect a small fixed batch of varied landings, split by front, back
   and partial kneel. Try the available guides on the same states. Count
   failed searches too. Report time to rise, search time, contact under
   load and the fraction staying up and advancing the stone at least 1 m
   over 3.5 s. Review short clips alongside the numbers.
3. Use those results to choose a guide from body and stone state. If no
   guide works for back landings, focus search there first. Once there
   are enough varied successes, train a small feedback policy from them
   and compare it with the planner on held-out landings. Keep Classic
   frozen so changes in recovery are easy to attribute.

Defer a learned high-level controller until the recovery-to-push handoff
works across varied landings. [README](README.md) contains the experiment
history and [LITERATURE](LITERATURE.md) has the research notes.
