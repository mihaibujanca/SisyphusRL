# The hand on his head

Run this from the checkout with Python 3.12, uv and FFmpeg with libx264.

```sh
uv run replay.py pause
```

This reproduces `26_pause_50kg.mp4`, including the fall when Classic
resumes. The command writes an MP4 and a 50 Hz trace in a new directory
under `runs/replays`. On the original machine the 550 simulation frames
matched the saved trace exactly and the rendered MP4 was byte-identical.
Rendering and contact dynamics may differ across machines.

The [replay](../sisyphus/pause.py) starts seed 180 with Classic on the
9° Combined hill and the 50 kg stone. At 4 s a fresh recurrent balance
controller takes over for 5 s. At 9 s Classic restarts its clock and
reads the current contacts. Keep watching for another 2 s. The simulation
never stops and the body and stone are never repositioned.

The [weights](../policies/pause_rnn.npy) are the original unscaled RNN
comparison checkpoint, copied unchanged from `runs/compare_01/rnn/policy.npy`.
Use the included file for reproduction. It came from the old balance
experiment with training seed 42, push seed 123 and 100 generations.
The RNN observes the body alone. It has no target for the hand and no
input describing the stone. The near hand overlaps the head in side view.
The hand and head are separated in depth, and the model has no self-collision.

## Timing

```sh
uv run replay.py pause --pause-at 6
uv run replay.py pause --pause-at 6.08
uv run replay.py pause --seed 216 --pause-at 8
uv run --locked python -m sisyphus.pause runs/timing
uv run --locked python -m sisyphus.pause runs/same-stride --times 1.92 2.96 4 5.04 6.08 7.12 8.16 9.2
```

The first sweep tried 0.2 to 10 seconds in 0.2 s steps, once per time
on the original start and 24 further starts (216–239). Each trial begins
from the same seed's opening pose. These are repeated measurements on
25 starts. Classic fell early before 30 scheduled pauses on seed 229 and
reached the upper section before four more pauses on other starts.
The CSV retains these missed requests.

| Five-second pause | Original start | Other starts | Total |
| --- | ---: | ---: | ---: |
| Reached the pause | 50/50 | 1,166/1,200 | 1,216/1,250 |
| Gesture for at least 1 s | 50/50 | 1,157/1,166 | 1,207/1,216 |
| Gesture throughout the final second | 46/50 | 1,061/1,166 | 1,107/1,216 |
| Fell during the pause | 4/50 | 105/1,166 | 109/1,216 |
| Passed the strict standing and stone test | 8/50 | 222/1,166 | 230/1,216 |

The median longest gesture was 4.62 s. For the visual test, the right
palm centre must lie within the head radius (9 cm) in the slope plane,
with the head at least 1 m high. This is measured after each action and
never fed back to the controller. A fall means a head below 60% of standing
height for 0.1 s. The strict test separately requires no fall, the
[balance benchmark](../sisyphus/balance.py) throughout the final second
and at most 2 cm of stone travel range in that second. A motionless lean
can miss its 95% height cutoff.

At 4 seconds, 24 of 25 starts passed the strict test. On seed 180 the
gesture appeared even at all four failed timings (1.8, 5, 6 and 7 s).
A follow-up sampled the same point in Classic's 1.04 s stride as the
original pause. At 5.04, 6.08, 7.12, 8.16 and 9.20 s, all 24 starts
that reached each timing passed the strict test. At 6.00 s the same 24
all fell. The precise state at entry matters. These results cover the
first Classic climb only. A reliable restart remains separate work.
