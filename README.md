# Curious Agent

**Can an agent learn to explore just by chasing what surprises it?**

A reinforcement learning agent that never finds a reward never learns anything. This project gives one a second reason to act: curiosity. A small world model tries to predict what each move will do, and the agent gets paid when the prediction is wrong.

> 🚧 **Work in progress.** I'm building this from scratch to learn it properly, so expect things to change and break.

![Paid for surprise, the agent learned to spin in circles](images/spinner.png)

## The question

Curiosity has a famous weakness, the **noisy TV problem**. Put a screen of random static in the maze and it can never be predicted, so a curious agent may stare at it forever.

Most world models predict the raw next view. A **JEPA** (joint-embedding predictive architecture) predicts a compact *summary* of it instead, so in principle it could learn to leave the static out. This project tests whether that really helps.

## How it works

1. **PPO** plays the maze and picks the moves.
2. The **JEPA** looks at the current view and the move, and predicts a summary of the next view.
3. **Surprise** is how wrong that prediction was.
4. The agent's reward is the goal reward plus a little extra for surprise:

$$r_t = r^{\text{goal}}_t + \beta \cdot \text{surprise}_t$$

Everything runs in [MiniGrid](https://minigrid.farama.org/), where the agent only sees a 7×7 patch in front of it. All of it trains on a laptop CPU.

![Example mazes: DoorKey, 4-room MultiRoom and 6-room MultiRoom](images/mazes.png)

## Progress

| Phase | What | Status |
| --- | --- | --- |
| 0 | PPO baseline | ✅ Done |
| 1 | JEPA world model, trained on random play | ✅ Done |
| 2 | Pay the agent for surprise | 🔨 In progress |
| 3 | Other curiosity methods to compare with | ⬜ |
| 4 | Add the noisy TV | ⬜ |
| 5 | Full experiments with several seeds | ⬜ |
| 6 | Write-up | ⬜ |

## Results so far

All of these are **single runs (one seed)**, so treat them as early signs, not conclusions.

**PPO works when it can find the goal, and learns nothing when it can't**

| Maze | Random agent | PPO, 300k steps |
| --- | --- | --- |
| DoorKey 5×5 | 7% | **100%** |
| MultiRoom, 4 rooms | not run | **0%** |
| MultiRoom, 6 rooms | 0% | **0%** |

**The world model learned what moves do**

- On moves it had never seen, its error is about **16× lower** than guessing "nothing changes" (0.057 vs 0.908).
- A linear probe on its *predicted* next state can tell what will be in front of the agent after the move **98.5%** of the time. With an untrained model it's 70%.

**Paying for surprise went wrong in an interesting way**

The agent learned to spin on the spot: **96% of its moves were turns**, and it still never reached the goal. Turning always shows it something it didn't predict, and the model has no memory, so its own room stays surprising forever. Fixing that is what I'm working on now.

## Run it

```bash
pip install torch gymnasium minigrid numpy matplotlib tensorboard

python collect_data.py     # 1. record 200k random moves
python train_jepa.py       # 2. train the world model on them
python probe_jepa.py       # 3. check what it learned
python ppo_curious.py      # 4. train the curious agent
```

Needs Gymnasium 1.1 or newer. Settings such as the maze, the seed and `beta` are in the `Args` class at the top of each script. To watch training, run `tensorboard --logdir runs`.

## What's in here

| File | What it does |
| --- | --- |
| `ppo_minigrid.py` | plain PPO, the baseline |
| `ppo_curious.py` | the same PPO, paid for surprise |
| `models/jepa.py` | the world model |
| `collect_data.py` | records random play |
| `train_jepa.py` | trains the world model |
| `probe_jepa.py` | tests what the world model learned |
| `random_baseline.py` | how well random moves do |
| `results.md` | raw result tables |

## Things I learned the hard way

- **Read deprecation warnings.** `MultiRoom-N4-S5-v0` quietly builds 6 rooms, not 4. The `v1` version fixes it.
- **Test the dumb version first.** My first probe scored 99.8%. An untrained network scored 99.7%.
- **Watch the episode boundaries.** When an episode ends, the environment has already loaded the next maze. Compare across that gap and every ending looks hugely surprising.

## Built on

- [CleanRL](https://github.com/vwxyzjn/cleanrl), whose PPO the training loop follows
- Pathak et al. (2017), *Curiosity-driven Exploration by Self-supervised Prediction*
- Burda et al. (2018), *Large-Scale Study of Curiosity-Driven Learning*
- Grill et al. (2020), *Bootstrap Your Own Latent*
- Bardes et al. (2022), *VICReg*

Built with help from Claude as a tutor and coding assistant.

---

Made by Wildan, first-year engineering student at BITS Pilani.
