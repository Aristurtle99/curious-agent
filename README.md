# Curious Agent

**Can an agent learn to explore just by chasing what surprises it? And what happens when you put a TV full of static in front of it?**

A reinforcement learning agent that never finds a reward never learns anything. This project gives one a second reason to act: curiosity. A small world model tries to predict what each move will do, and the agent gets paid when the prediction is wrong.

![Without the TV both agents learn to reach the goal. With it, all six runs stay at zero](images/noisy_tv_result.png)

*Thin lines are single runs, thick lines are the average of three seeds.*

**The short version**

- Plain PPO never solves the maze. Paying for surprise alone doesn't help either, because the agent learns to spin in circles.
- Adding a memory of what it has already seen fixes that. The two agents that use it reach the goal in 98% and 92% of mazes on average.
- Adding two or three flickering wall cells takes it back to **0%**, on every seed, with or without the world model.

> The experiments are done. A blog post about it is on the way.

## The question

Curiosity has a famous weakness, the **noisy TV problem**. Random static can never be predicted, so a curious agent may stare at it forever.

Many world models predict the raw next view. A **JEPA** (joint-embedding predictive architecture) predicts a compact *summary* of it instead, so in principle it could learn to leave the static out. This project tests whether that really helps the agent.

## How it works

1. **PPO** plays the maze and picks the moves.
2. The **JEPA** looks at the current view and the move, and predicts a summary of the next view.
3. **Surprise** is how wrong that prediction was.
4. The **memory** keeps a list of everything seen this episode: which object, in which cell, in what colour and state. A move earns a bonus only if it shows something that isn't on the list.
5. The agent's reward is the goal reward plus a small bonus, scaled to a steady size:

$$r_t = r^{\text{goal}}_t + \beta \cdot \frac{\text{bonus}_t}{\text{typical bonus}}$$

The two agents differ only in what a new sight pays:

| Agent | Bonus when a move shows something new |
| --- | --- |
| Memory only | always 1 |
| JEPA + memory | the JEPA's surprise |

Everything runs in [MiniGrid](https://minigrid.farama.org/), where the agent only sees a 7×7 patch in front of it. The TV is a stretch of wall in the first room, two or three cells long, that shows a new random picture after every move. Each run is 600k steps and takes about 6 minutes on a laptop CPU.

![Example mazes: DoorKey, 4-room MultiRoom and 6-room MultiRoom](images/mazes.png)

## Results

Success means reaching the goal, over the last 100 episodes of training. More detail is in [`results.md`](results.md).

### 1. PPO learns nothing when it never finds the goal

| Maze | Random agent | PPO, 300k steps |
| --- | --- | --- |
| DoorKey 5×5 | 7% | **100%** |
| MultiRoom, 4 rooms | not run | **0%** |
| MultiRoom, 6 rooms | 0% | **0%** |

*One seed.*

### 2. The world model learned what moves do

- On moves it had never seen, its error is about **16× lower** than guessing "nothing changes" (0.057 vs 0.908).
- A linear probe on its *predicted* next state can tell what will be in front of the agent after the move **98.5%** of the time. With an untrained model it's 70%.

### 3. Paying for surprise alone made the agent spin

![Paid for surprise, the agent learned to spin in circles](images/spinner.png)

**96% of its moves were turns**, and it never reached the goal. The JEPA has no memory, so every turn is a fresh guess. Letting it keep learning from the agent's own moves didn't help: the agent still spent 91% of its moves turning, and turns got *more* surprising, not less. *(One seed each.)*

### 4. A memory fixes it, and a TV breaks it

| Agent | TV | Seed 1 | Seed 100 | Seed 200 | Average |
| --- | --- | --- | --- | --- | --- |
| Memory only | off | 96% | 97% | 100% | **98%** |
| JEPA + memory | off | 81% | 99% | 96% | **92%** |
| Memory only | on | 0% | 0% | 0% | **0%** |
| JEPA + memory | on | 0% | 0% | 0% | **0%** |

Without the TV, the memory is enough to solve the maze. The gap between the two agents comes mostly from one run, so three seeds can't say whether the JEPA helps or hurts.

### 5. Same score, different failure

| With the TV on | Moves that are turns | TV in view |
| --- | --- | --- |
| Memory only | 31 to 32% | 96 to 97% |
| JEPA + memory | 91 to 94% | 95 to 97% |

*Averages over the last 20 training iterations, lowest to highest seed.*

The memory-only agent keeps the TV in view and collects its bonus. The JEPA agent goes back to **spinning next to it**.

The JEPA itself mostly ignores the static: it was about 4× less surprised by the TV than by walking to the goal. But the flicker keeps telling the memory "this is new", and that switches the pay for spinning back on. While spinning, the memory called 61% of moves new with the TV on, and 3% with it off. *(Side measurements on a seed 1 rerun, done by Claude.)*

So a world model that ignores the noise didn't protect the agent, because the noise got in through the memory instead.

## What this doesn't show

- It's one maze, one kind of TV and three seeds. All runs start from the same pretrained JEPA.
- There's no agent here that predicts raw views, so this isn't a full JEPA vs pixels comparison.
- The memory uses the agent's exact position in the maze, which a real agent wouldn't have.
- **The main lesson isn't new.** Paying only for the first visit in an episode is already part of [NovelD](https://neurips.cc/virtual/2021/poster/26335) (2021), and [E3B](https://arxiv.org/abs/2210.05805) (2022) explains why that kind of memory stops working once every view looks different. I ran into both while building this.

## Run it

```bash
pip install torch gymnasium minigrid numpy matplotlib tensorboard

python collect_data.py     # 1. record 200k random moves
python train_jepa.py       # 2. train the world model on them
python probe_jepa.py       # 3. check what it learned

# 4. train an agent: pick a seed, and switch the JEPA's pay and the TV on or off
python ppo_curious.py --seed 1 --jepa on --tv off

python run_seeds.py        # 5. or run all four setups on seeds 100 and 200
python watch_agent.py      # watch the newest agent play, one maze per training iteration
```

Needs Gymnasium 1.1 or newer. The other settings are in the `Args` class at the top of each script. To see the training curves, run `tensorboard --logdir runs`.

## What's in here

| File | What it does |
| --- | --- |
| `ppo_minigrid.py` | plain PPO, the baseline |
| `ppo_curious.py` | the same PPO with the curiosity bonus |
| `models/jepa.py` | the world model |
| `memory.py` | the memory of what has been seen this episode |
| `noisy_tv.py` | puts the TV in the maze |
| `run_seeds.py` | repeats the four main setups on new seeds |
| `watch_agent.py` | plays back a trained agent |
| `collect_data.py` | records random play |
| `train_jepa.py` | trains the world model |
| `probe_jepa.py` | tests what the world model learned |
| `random_baseline.py` | how well random moves do |
| `results.md` | all result tables |

## Things I learned the hard way

- **Look at how an agent fails, not just its score.** Two agents at 0% were doing completely different things.
- **One seed can fool you.** On seed 1 the memory beat the JEPA by 15 points. On the next two seeds the gap was 2 points the other way, then 4.
- **Test the dumb version first.** My first probe scored 99.8%. An untrained network scored 99.7%.
- **Nearby seeds aren't independent.** 16 mazes run in parallel, seeded `seed`, `seed + 1`, and so on, so seeds 1, 2 and 3 share about 90% of their mazes. That's why the seeds here are 1, 100 and 200.
- **Read deprecation warnings.** `MultiRoom-N4-S5-v0` quietly builds 6 rooms, not 4. The `v1` version fixes it.
- **Watch the episode boundaries.** When an episode ends, the environment has already loaded the next maze. Compare across that gap and every ending looks hugely surprising.

## Built on

- [CleanRL](https://github.com/vwxyzjn/cleanrl), whose PPO the training loop follows
- Pathak et al. (2017), *Curiosity-driven Exploration by Self-supervised Prediction*
- Burda et al. (2018), *Large-Scale Study of Curiosity-Driven Learning*
- Grill et al. (2020), *Bootstrap Your Own Latent*
- Zhang et al. (2021), *NovelD: A Simple yet Effective Exploration Criterion*
- Bardes et al. (2022), *VICReg*
- Henaff et al. (2022), *Exploration via Elliptical Episodic Bonuses* (E3B)

Built with help from Claude as a tutor and coding assistant.

---

Made by Wildan, first-year engineering student at BITS Pilani.
