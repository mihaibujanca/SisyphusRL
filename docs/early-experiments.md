# What did Sisyphus expect at the top?

Teach him to push the stone on a hill he can climb. Then change the hill.
How many falls will it take before he stops expecting to reach the top?

In the second film, the model that predicted the reward stayed frozen.
We could watch its predictions diverge from what Sisyphus earned, but
we never gave it a chance to change its mind.

## A hill he could climb

In [`v2-trained`][training], a scripted controller braced a planar biped
against a 38 kg stone on a 9° incline. A policy trained with PPO made
small corrections to the controller's joint targets. Each time the stone
reached the summit at x = 7.9 m, the simulation moved Sisyphus back down
the hill and put the stone in his hands again.

The best policy averaged 2.3 summits per episode in evaluation. In
[`sisyphus_trained_v2.mp4`][first-film] he made it twice, at 13.1 and
27.6 seconds.

## A hill he couldn't climb

In [`3081f74`][second], a slippery strip began at x = 5.9 m. Sisyphus
could no longer get enough purchase to push the stone to the flag.
A stone chock caught the boulder at the foot of the hill.

The reward worked like a ratchet. Each new high point on a climb paid
once. He kept the reward when the stone rolled back. Once the stone
settled more than a metre below its peak, he could earn that ground
again. The 50-point summit bonus remained out of reach. The [physics
notes][physics] explain the limits on how far he could reach or throw.

In [`sisyphus_camus.mp4`][second-film], a policy trained on the second
hill controls the movement. A separate model, the critic trained on the
first hill, watches the same climb. Its predictions only feed the graph.
When the climber falls and the episode ends, this version resets the scene.

| Trace | What it shows |
| --- | --- |
| Gold | The earlier critic's estimate of future discounted reward |
| Grey | The discounted reward actually received from that moment onwards |
| White | Immediate reward, clipped for display |
| Red | Stamina |

The [renderer][renderer] fits a single scale factor to the gold trace
over the whole film because the training checkpoint omitted the reward
scale. The gap between the lines is useful for seeing *when* prediction
and outcome diverge. Its size depends on that fit.

## What would he learn on the way down?

One experiment left open is to let him remember every fall but learn
more from a pleasant surprise than a disappointment. Keep the hill,
stone and rewards fixed. Compare equal learning rates with a higher
rate for positive prediction errors. How much unexpectedly good going
would undo the effect of a thousand falls?

For a viewer to see a difference, the prediction has to change a choice.
Give each Sisyphus a say in how he gets back on his knees. Could you tell
them apart with the graph switched off?

## Render the second film

The original film is 60 seconds long. To run its tests and render a
separate copy, start at the repository root with Python 3.12 and uv.
The first command creates a detached checkout in a fresh sibling directory.

```sh
git worktree add --detach ../SisyphusRL-camus 3081f74
cd ../SisyphusRL-camus
uv run --locked pytest tests/test_smoke.py -q
uv run --locked python scripts/run.py video \
    --ckpt runs/doomed_v1/ckpt_1802240.pt \
    --value-ckpt runs/residual_v2/ckpt_1601536.pt \
    --overlay --caption --seconds 60 --out camus_replay.mp4
```

This pair of checkpoints reproduced the archived MP4 byte for byte on
the development machine. Use `--seconds 90` for a longer take. The closing caption reads
*Il faut imaginer Sisyphe heureux.*

By `6e07f92`, the film had been renamed `sisyphus_camus_backup.mp4`.
The [later simulation][slip] changed grip across the entire floor when
the stone passed x = 5 m and restored it below x = 2 m. The fixed
strip belongs to the earlier film.

[training]: https://github.com/mihaibujanca/SisyphusRL/commit/bb1a88a583f4a25a431148d1181a37ce989316b9
[first-film]: https://github.com/mihaibujanca/SisyphusRL/blob/3081f7471677270f566c151a48c40b55426226bb/sisyphus_trained_v2.mp4
[second]: https://github.com/mihaibujanca/SisyphusRL/tree/3081f7471677270f566c151a48c40b55426226bb
[second-film]: https://github.com/mihaibujanca/SisyphusRL/blob/3081f7471677270f566c151a48c40b55426226bb/sisyphus_camus.mp4
[physics]: https://github.com/mihaibujanca/SisyphusRL/blob/3081f7471677270f566c151a48c40b55426226bb/PHYSICS.md
[renderer]: https://github.com/mihaibujanca/SisyphusRL/blob/3081f7471677270f566c151a48c40b55426226bb/scripts/run.py#L133-L192
[slip]: https://github.com/mihaibujanca/SisyphusRL/blob/6e07f92ef26c3f336077e54ac7aae78b72225aa4/sisyphus/env.py#L25-L39
