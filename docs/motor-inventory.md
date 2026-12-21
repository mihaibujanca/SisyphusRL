# What can the next policy ask for?

On the **50 kg, 9° Combined hill**, the strongest decision point is a
**settled landing, before recovery planning**. Choose the gait for the
next attempt. Preview the rise with that gait, then execute it with the
same gait. The gait affects the next fall as well as the climb.

For a first experiment I would expose **Braced and Stoic**. Keep **Classic**
as the familiar slower reference and measure retries. Keep Low and Thigh
for experiments where getting past the crest is allowed. All names here
refer to saved weights.

## Which commands work?

| Request | What the body can do now | Limit |
| --- | --- | --- |
| Get up and resume pushing | Search from the actual landing, preview eight seconds with the chosen gait, execute the rise, then use live feedback for pushing | The rise runs open loop. A new disturbance can invalidate it. Planning takes wall time. |
| Choose how to rise | Rank passing candidates by direct, roll, quick or compact. Explore among those available | On [12 earlier back landings](evaluation.md#style-and-exploration), a roll was available on all 12 and a direct rise on seven. A preference can fall back to another movement. |
| Change pace | Pick a gait with a different typical pace | Gait also changes posture, contact and the next landing. No independent target speed or effort budget. |
| Change gait immediately | Replace weights and frequency while keeping time and palm loads | Strong dependence on switch timing and direction. |
| Keep trying as ground is lost | [Stride gain](expression.md#can-you-still-tell-them-apart-when-the-landing-changes) changes the learned rhythm continuously with downhill speed | Experimental. One high-gain Stoic run lost the stone and timed out. |
| Regain hand contact | The planner checks future support and combined palm pressure near the stone | No independent approach, place-both-hands or retrieve-a-distant-stone command. |
| Pause during Classic | The [recurrent balance controller](pause.md) can brace against the stone for five seconds at selected points in the stride | The abrupt restart fails. A [planned transition](pause.md#resuming-classic) got Classic back uphill on 219 of 262 surviving pauses. This is a separate first-climb experiment. |

The old [balance and feedback experiments](recovery.md) are separate.
The live loop uses [Cycle](../sisyphus/cycle.py), and the terrain controls
the loss and restoration of grip. Neither the old controllers nor changes
to the hill are actions in this inventory.

## Choosing the next push

Seeds 180–203 vary the initial arm angles. Each first attempt starts with
Classic. There were 23 rollbacks and one early fall (183), all on his back.
All 24 reached planning. Each row uses those same landings with unrestricted
search and the [hold check](evaluation.md#getting-up-and-continuing-at-any-pace).

- **Chosen before planning** uses the requested gait during both the shortlist
  and the full preview. The selected rise can change.
- **Chosen late** uses exactly the Classic rise and substitutes the gait at
  handoff. Classic is the common control.
- **Return** means the stone reached the steeper section at x = 4.21 m
  on the first recovery. The time column includes the rise, excludes planner
  wall time, and gives the median over successful planned returns.

| Gait | Chosen before planning | Chosen late | Median landing to return |
| --- | ---: | ---: | ---: |
| Classic | 20/24 | 20/24 | 25.76 s |
| Braced | 24/24 | 13/24 | 16.65 s |
| Stoic | 24/24 | 7/24 | 14.04 s |
| Low | 24/24 | 7/24 | 11.78 s |
| Thigh | 23/24 | 20/24 | 14.22 s |

Stoic got back sooner than Braced on 22 of 24 matched starts. The median
paired difference was 2.75 s. All five planned variants passed the live
support test on 24/24. Classic pushed a metre on 22/24. Its four second
falls came 8.48–16.52 s after handoff, outside the eight-second preview.
All four returned on the next recovery. The [earlier 62/64](evaluation.md#current-50-kg-result)
remains a separate sample. The new set shows why a retry matters.

## Which gaits keep the loop going?

First climb from contact, each gait active from the start on seeds 180–203.
Continue past the upper section to a rollback, fall or stone centre at x = 6 m
on the level summit.

| Gait | Reached upper section | Rolled back | Reached summit | Fell early |
| --- | ---: | ---: | ---: | ---: |
| Classic | 23 | 23 | 0 | 1 |
| Braced | 24 | 24 | 0 | 0 |
| Stoic | 24 | 24 | 0 | 0 |
| Low | 24 | 0 | 24 | 0 |
| Thigh | 9 | 0 | 9 | 15 |

This also matters after recovery. On seeds 180–183 the four Low returns
continued over the crest without a second landing in 120 seconds. With
Thigh, two passed the crest, one stalled below it, and one rolled back
but timed out on the following Classic attempt.

### Continuous changes of gait

On 12 further starts (204–215), run Classic to the first landing. On even
seeds request Braced, Stoic, Classic in order. On odd seeds swap the first
two requests. Each request is made before planning. There are no resets.

| Decision | Landings | Reached upper section |
| --- | --- | ---: |
| First | 12 back | 12/12 |
| Second | 6 front, 6 back | 12/12 |
| Third | 6 front, 6 back | 11/12 |

Eleven of twelve runs completed all three returns. Seed 210 fell again
during the last Classic attempt. These 36 decisions share 12 histories.
The last climb ends at the upper section, so the test says nothing about
a fourth return.

### Does the choice affect the next landing?

Replay the first decision on 204–215 with the other gait and repeat that
gait at the second decision. All 12 pairs had identical saved simulator
and planner states at the first landing. Across the two runs per seed,
**Braced led to 12 front landings and Stoic to 12 back landings**. The
gait stays active through the descent. No part of the controller requested
a landing direction. The initial rise and the following push can both
change when the preview changes.

| Gait after first landing | Next landing | Then Braced | Then Stoic |
| --- | --- | ---: | ---: |
| Braced | Front, 12/12 | 6/6 returned | 6/6 returned |
| Stoic | Back, 12/12 | 6/6 returned | 6/6 returned |

The last two columns use different halves of the seeds. This is a small
sample of one hill and one opening controller, with a fixed search seed.
The effect is worth testing on more varied starting states. It already
gives the next policy a consequence to anticipate beyond immediate speed.

### Abrupt changes during the opening climb

Each column is a different switch time in seconds from contact. Entries
count climbs reaching the upper section after switching. Seed 183 fell
before every switch out of Classic, leaving 23 eligible starts. Within
each row the columns reuse the same seeds.

| From → to | 3.2 | 3.4 | 3.6 | 3.8 | 4.0 | 4.2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Classic → Braced | 23/23 | 23/23 | 23/23 | 23/23 | 23/23 | 23/23 |
| Braced → Classic | 24/24 | 0/24 | 0/24 | 0/24 | 24/24 | 24/24 |
| Classic → Stoic | 23/23 | 23/23 | 14/23 | 23/23 | 0/23 | 23/23 |
| Stoic → Classic | 24/24 | 24/24 | 24/24 | 24/24 | 0/24 | 20/24 |

[PushController.select](../sisyphus/push.py) preserves elapsed time.
Different clock frequencies can change phase instantly. These results
do not isolate phase from the current pose and contact conditions.

## Suggested stopping point

Freeze the weights for the first experiment where a decision lasts one
attempt. There is enough variation in time and landing to study a choice.
Before training, expose the decision in the live loop and test it on fresh
starts against always choosing each gait. Record the requested and executed
action, simulated duration, progress, next landing, retry and failure.
Include planner cost separately. Bound waits and return an explicit failure
if no plan or next landing appears. A failed trial must stay in the results.

A practical check is whether two different choices from the same landing
both produce another decision and lead to measurably different outcomes.
If the question requires changing speed mid-stride, staying still under
load or refusing to push, those experiments need their own motor tests.


## Reproduce the inventory

Use a fresh directory. The [gait evaluator](../sisyphus/evaluate_gaits.py)
records each scheduled choice in `results.csv`. The two gait columns are
the requested live gait and the preview gait. Check `recovery_requested`
and `outcome` before counting a scheduled choice as executed. Each recovery
run also saves traces and decision snapshots. The commands below regenerate
the same initial states from seed. The original paired runs reused first
landing snapshots and the late runs reused the exact Classic plan.

```sh
root=runs/inventory-replay
uv run --locked python -m sisyphus.evaluate_gaits "$root/open" --openings --seeds $(seq 180 203)

for gait in classic braced stoic low thigh; do
    uv run --locked python -m sisyphus.evaluate_gaits "$root/$gait" --order "$gait" --seeds $(seq 180 203)
    if [ "$gait" != classic ]; then
        uv run --locked python -m sisyphus.evaluate_gaits "$root/late-$gait" --late --order "$gait" --seeds $(seq 180 203)
    fi
done

uv run --locked python -m sisyphus.evaluate_gaits "$root/retry" --order classic classic --seeds 180 187 192 200
uv run --locked python -m sisyphus.evaluate_gaits "$root/even" --order braced stoic classic --seeds 204 206 208 210 212 214
uv run --locked python -m sisyphus.evaluate_gaits "$root/odd" --order stoic braced classic --seeds 205 207 209 211 213 215
uv run --locked python -m sisyphus.evaluate_gaits "$root/twice-stoic" --order stoic stoic --seeds 204 206 208 210 212 214
uv run --locked python -m sisyphus.evaluate_gaits "$root/twice-braced" --order braced braced --seeds 205 207 209 211 213 215
for gait in low thigh; do
    uv run --locked python -m sisyphus.evaluate_gaits "$root/continue-$gait" --order "$gait" classic --seeds 180 181 182 183
done
```

The trial budget defaults to 55 seconds per scheduled recovery plus 10
seconds for the run. The original three-return and retry checks used
165 and 115 seconds respectively. All finished within the shorter budgets.
The unswitched crest test stops at the first rollback, fall or summit.
A rollback alone does not establish that the pair settled together.
