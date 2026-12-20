"""
Phase 1.1: collect random-play transitions for training the JEPA world model.

Every row we save is one transition:  (obs_t, action_t, next_obs_t)
plus some "answer key" labels we will use later for the linear probe
(the probe checks whether the JEPA's embedding has learned useful things).
"""

import time
import numpy as np
import gymnasium as gym
import minigrid  # registers the MiniGrid-* environments
from minigrid.wrappers import ImgObsWrapper

# ---------------- settings ----------------
ENV_IDS = ["MiniGrid-DoorKey-5x5-v0", "MiniGrid-MultiRoom-N4-S5-v0"]
STEPS_PER_ENV = 100_000          # 2 envs x 100k = 200k transitions total
SEED = 0
OUT_PATH = "data/random_transitions.npz"


def collect(env_id, n_steps, seed):
    env = ImgObsWrapper(gym.make(env_id))
    env.action_space.seed(seed)              # makes the random actions repeatable
    rng = np.random.default_rng(seed)

    obs_list, act_list, next_obs_list, done_list = [], [], [], []
    ahead_list, carrying_list, pos_list, dir_list = [], [], [], []

    obs, _ = env.reset(seed=seed)
    for step in range(n_steps):
        action = int(rng.integers(0, 7))     # uniformly random move, 0..6

        # ---- labels about the CURRENT state (answer key for the probe) ----
        # In the 7x7 view the agent sits at column 3, row 6 (bottom middle),
        # facing "up" the grid. So the cell straight ahead is [3, 5].
        ahead_object = obs[3, 5, 0]          # object code of the cell ahead
        base = env.unwrapped
        carrying_key = int(base.carrying is not None and base.carrying.type == "key")
        agent_pos = tuple(base.agent_pos)    # (x, y) on the full grid
        agent_dir = base.agent_dir           # 0=right, 1=down, 2=left, 3=up

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        obs_list.append(obs)
        act_list.append(action)
        next_obs_list.append(next_obs)       # the real next view, even at episode end
        done_list.append(done)
        ahead_list.append(ahead_object)
        carrying_list.append(carrying_key)
        pos_list.append(agent_pos)
        dir_list.append(agent_dir)

        if done:
            obs, _ = env.reset()             # new maze; the next transition starts fresh
        else:
            obs = next_obs

    env.close()
    return dict(
        obs=np.array(obs_list, dtype=np.uint8),             # (N, 7, 7, 3)
        action=np.array(act_list, dtype=np.int64),          # (N,)
        next_obs=np.array(next_obs_list, dtype=np.uint8),   # (N, 7, 7, 3)
        done=np.array(done_list, dtype=bool),               # (N,)
        ahead=np.array(ahead_list, dtype=np.int64),         # (N,)
        carrying=np.array(carrying_list, dtype=np.int64),   # (N,)
        pos=np.array(pos_list, dtype=np.int64),             # (N, 2)
        dir=np.array(dir_list, dtype=np.int64),             # (N,)
    )


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)

    parts = []
    for i, env_id in enumerate(ENV_IDS):
        start = time.time()
        d = collect(env_id, STEPS_PER_ENV, SEED + i)
        d["env"] = np.full(STEPS_PER_ENV, i, dtype=np.int64)   # 0 = DoorKey, 1 = MultiRoom
        parts.append(d)
        print(f"{env_id}: {STEPS_PER_ENV:,} steps in {time.time() - start:.1f}s, "
              f"{d['done'].sum():,} episodes ended")

    # glue the two environments' data together
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(OUT_PATH, **data)

    # ---- quick sanity report ----
    n = len(data["action"])
    print(f"\nsaved {n:,} transitions to {OUT_PATH}")
    print("obs shape:", data["obs"].shape, " next_obs shape:", data["next_obs"].shape)
    print("action counts:", np.bincount(data["action"], minlength=7))
    print("carrying key in", f"{data['carrying'].mean():.1%}", "of steps")
    names = {1: "empty", 2: "wall", 4: "door", 5: "key", 8: "goal"}
    vals, counts = np.unique(data["ahead"], return_counts=True)
    print("cell ahead:", {names.get(int(v), int(v)): int(c) for v, c in zip(vals, counts)})
    changed = (data["obs"] != data["next_obs"]).any(axis=(1, 2, 3)).mean()
    print(f"view changed after the move in {changed:.1%} of transitions")
