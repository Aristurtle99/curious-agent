

## Phase 0.3: random agent baseline (500 episodes, seeds 0-499)

| Environment | Max steps | Successes | Success rate | Mean return | Mean length |
| --- | --- | --- | --- | --- | --- |
| MiniGrid-DoorKey-5x5-v0 | 250 | 34 | 0.068 | 0.0234 | 245.4 |
| MiniGrid-MultiRoom-N4-S5-v0 | 120 | 0 | 0.000 | 0.0000 | 120.0 |
## Phase 0.5: PPO on DoorKey-5x5 (seed 1, 300k steps, clipping ON)

| Metric | Value |
| --- | --- |
| Final success rate (last 100 episodes) | 1.00 |
| Episodes completed | 19,705 |
| Mean steps per episode (whole run) | ~15 |
| Final entropy | 0.053 |
| Final value loss | 0.0000 |
| Speed | 3,481 steps/s (~86 s total) |
| Random baseline success, for comparison | 0.068-0.076 |

## Phase 0.5b: clipping ablation on DoorKey-5x5 (seed 1, 300k steps)

| Setting | Final success (last 100) | Episodes | Final entropy | Speed |
| --- | --- | --- | --- | --- |
| Clipping ON | 1.00 | 19,705 | 0.053 | 3,481 steps/s |
| Clipping OFF | 1.00 | 20,391 | 0.054 | 3,806 steps/s |

Both solved it. At lr 2.5e-4 with 4 epochs, updates rarely leave the ±20% band, so the clip rarely activates on this easy task. Single seed, so not conclusive. Possible stress test: lr 1e-3, 10 epochs.

## Phase 0 summary: the problem, measured (seed 1)

| Agent | DoorKey-5x5 success | MultiRoom-N4 success |
| --- | --- | --- |
| Random | 0.068-0.076 | 0.000 (0/500) |
| PPO, 300k steps, clipping ON | **1.00** | **0.00** (all 2,480 episodes timed out) |
| PPO, 300k steps, clipping OFF | 1.00 | not run |

PPO learns when reward is reachable and learns nothing when it isn't. MultiRoom final entropy 1.851 (about ln 7, never committed);


