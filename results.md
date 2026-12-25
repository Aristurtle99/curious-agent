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

PPO learns when reward is reachable and learns nothing when it isn't. MultiRoom final entropy 1.851 (about ln 7, never committed).

Note: `MultiRoom-N4-S5-v0`, used above, really builds 6 rooms. Everything from Phase 2 on uses `v1`, which has 4. Plain PPO also scores 0.00 on `v1` (seed 1, 300k steps).

## Phase 1: the JEPA world model (one seed)

| Measure | JEPA | Compared with |
| --- | --- | --- |
| Prediction error on unseen moves | **0.057** | 0.908 for guessing "nothing changes" |
| Probe: what will be ahead after the move | **98.5%** | 70.0% untrained JEPA, 79.1% current view + action, 58.0% always guessing the most common answer |

## Phase 2: paying for curiosity (seed 1, MultiRoom-N4-S5-v1, no TV)

| Agent | Steps | Final success (last 100) | Moves that are turns |
| --- | --- | --- | --- |
| Surprise as pay, frozen JEPA, beta 0.2 | 300k | 0.00 | 96% |
| Surprise as pay, steady size, JEPA keeps learning, beta 0.02 | 300k | 0.00 | 91% |

In the second run, the surprise of a turn went up during training, from 0.146 (first 10 iterations) to 0.229 (last 10).

## Phases 2, 4 and 5: with a memory, with and without the noisy TV

600k steps, beta 0.02, MultiRoom-N4-S5-v1, 12 runs. "Turns" and "TV in view" are averages over the last 20 training iterations.

| Agent | TV | Seed | Final success (last 100) | First reached 50% | Goals / episodes, whole run | Turns | TV in view |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Memory only | off | 1 | **0.96** | 238k steps | 9,602 / 13,467 | 28% | |
| Memory only | off | 100 | **0.97** | 223k steps | 10,573 / 13,916 | 33% | |
| Memory only | off | 200 | **1.00** | 172k steps | 14,953 / 17,624 | 25% | |
| JEPA + memory | off | 1 | **0.81** | 342k steps | 3,834 / 9,419 | 43% | |
| JEPA + memory | off | 100 | **0.99** | 225k steps | 9,584 / 13,345 | 34% | |
| JEPA + memory | off | 200 | **0.96** | 184k steps | 11,409 / 14,599 | 35% | |
| Memory only | on | 1 | **0.00** | never | 0 / 7,472 | 31% | 97% |
| Memory only | on | 100 | **0.00** | never | 0 / 7,472 | 31% | 97% |
| Memory only | on | 200 | **0.00** | never | 0 / 7,472 | 32% | 96% |
| JEPA + memory | on | 1 | **0.00** | never | 0 / 7,472 | 94% | 95% |
| JEPA + memory | on | 100 | **0.00** | never | 0 / 7,472 | 94% | 97% |
| JEPA + memory | on | 200 | **0.00** | never | 0 / 7,472 | 91% | 96% |

Average final success without the TV: memory only 0.98, JEPA + memory 0.92. Most of that gap comes from seed 1, so it isn't evidence that the JEPA hurts.

All runs start from the same pretrained JEPA. The seeds are far apart because seeds 1, 2 and 3 would share about 90% of their mazes.
