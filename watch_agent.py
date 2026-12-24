"""Watch the agent play one maze after every training iteration.

python watch_agent.py              newest run, from iteration 1, in order
python watch_agent.py --latest     always jump to the newest iteration (live view)
python watch_agent.py --start 100  begin at iteration 100
python watch_agent.py --every 10   only every 10th iteration
python watch_agent.py --fps 60     faster playback
python watch_agent.py --maze 2     the same maze every time
"""
import argparse
import glob
import os
import time

import gymnasium as gym
import minigrid
import torch
from minigrid.wrappers import ImgObsWrapper

from noisy_tv import NoisyTVWrapper
from ppo_curious import Agent


def newest_iteration(folder):
    files = sorted(glob.glob(f"{folder}/iter_*.pt"))
    if len(files) == 0:
        return 0
    return int(os.path.basename(files[-1])[5:9])


def build_env(snapshot, fps):
    env = gym.make(snapshot["env_id"], render_mode="human")
    env.unwrapped.metadata["render_fps"] = fps
    if snapshot["tv_on"]:
        env = NoisyTVWrapper(env)
    return ImgObsWrapper(env)


def play_one_maze(env, agent, maze):
    view, info = env.reset(seed=maze)
    moves = 0
    done = False
    while not done:
        view_tensor = torch.tensor(view).unsqueeze(0)
        with torch.no_grad():
            action, _, _, _ = agent.get_action_and_value(view_tensor)
        view, reward, terminated, truncated, info = env.step(action.item())
        moves += 1
        done = terminated or truncated
    return reward > 0, moves


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--latest", action="store_true")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--maze", type=int, default=None)
    options = parser.parse_args()

    run_folders = glob.glob("checkpoints/watch/*/")
    if len(run_folders) == 0:
        raise SystemExit("No saved agents yet. Start ppo_curious.py first.")
    folder = max(run_folders, key=os.path.getmtime)
    print("watching", folder)

    env = None
    agent = None
    iteration = options.start
    while True:
        if options.latest:
            iteration = max(newest_iteration(folder), 1)

        path = f"{folder}/iter_{iteration:04d}.pt"
        if not os.path.exists(path):
            time.sleep(0.5)      # training hasn't got there yet
            continue

        snapshot = torch.load(path)
        if env is None:
            env = build_env(snapshot, options.fps)
            agent = Agent(env.action_space.n)
        agent.load_state_dict(snapshot["agent"])

        success, moves = play_one_maze(env, agent, options.maze)
        result = "reached the goal" if success else "ran out of time"
        print(f"iteration {snapshot['iteration']:3d}/{snapshot['num_iters']} | steps {snapshot['steps']:6d} | "
              f"training success {snapshot['success_rate']:.2f} | this maze: {result} in {moves} moves")

        if not options.latest:
            iteration += options.every
            if iteration > snapshot["num_iters"]:
                break

    env.close()
