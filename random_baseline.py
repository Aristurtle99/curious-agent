import gymnasium as gym
import minigrid  
import numpy as np
import matplotlib.pyplot as plt


def run_random_agent(env_name, number_of_episodes):
    env = gym.make(env_name)
    env.action_space.seed(0)
    returns = []
    episode_lengths = []

    for episode in range(number_of_episodes):
        observation, info = env.reset(seed=episode)
        episode_return = 0.0
        episode_length = 0
        done = False

        while not done:
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            episode_return += reward
            episode_length += 1
            done = terminated or truncated

        returns.append(episode_return)
        episode_lengths.append(episode_length)

    max_steps = env.unwrapped.max_steps
    env.close()

    returns = np.array(returns)
    episode_lengths = np.array(episode_lengths)
    result = {
        "env_name": env_name,
        "episodes": number_of_episodes,
        "max_steps": max_steps,
        "successes": int(np.sum(returns > 0)),
        "success_rate": float(np.mean(returns > 0)),
        "mean_return": float(np.mean(returns)),
        "mean_length": float(np.mean(episode_lengths)),
        "returns": returns,
        "episode_lengths": episode_lengths,
    }
    return result


env_names = ["MiniGrid-DoorKey-5x5-v0", "MiniGrid-MultiRoom-N4-S5-v0"]
all_results = []
for env_name in env_names:
    print(f"running {env_name} ...")
    result = run_random_agent(env_name=env_name, number_of_episodes=500)
    all_results.append(result)


header = f"{'environment':<30} {'max steps':>9} {'successes':>9} {'success rate':>12} {'mean return':>11} {'mean length':>11}"
print()
print(header)
print("-" * len(header))
for result in all_results:
    print(f"{result['env_name']:<30} {result['max_steps']:>9} {result['successes']:>9} "
          f"{result['success_rate']:>12.3f} {result['mean_return']:>11.4f} {result['mean_length']:>11.1f}")


with open("results.md", "a") as results_file:
    results_file.write("\n## Phase 0.3: random agent baseline (500 episodes, seeds 0-499)\n\n")
    results_file.write("| Environment | Max steps | Successes | Success rate | Mean return | Mean length |\n")
    results_file.write("| --- | --- | --- | --- | --- | --- |\n")
    for result in all_results:
        results_file.write(f"| {result['env_name']} | {result['max_steps']} | {result['successes']} | "
                           f"{result['success_rate']:.3f} | {result['mean_return']:.4f} | {result['mean_length']:.1f} |\n")


figure, axes = plt.subplots(nrows=1, ncols=3, figsize=(15, 4))

short_names = ["DoorKey-5x5", "MultiRoom-N4"]
success_rates = [result["success_rate"] for result in all_results]
axes[0].bar(short_names, success_rates)
axes[0].set_title("Random agent success rate")
axes[0].set_ylabel("fraction of episodes reaching the goal")
axes[0].set_ylim(0, 1)

for plot_index, result in enumerate(all_results):
    axis = axes[plot_index + 1]
    axis.hist(result["episode_lengths"], bins=30)
    axis.axvline(result["max_steps"], linestyle="--", label="time limit")
    axis.set_title(f"{short_names[plot_index]}: episode lengths")
    axis.set_xlabel("steps until episode ended")
    axis.set_ylabel("number of episodes")
    axis.legend()

figure.tight_layout()
figure.savefig("random_baseline.png", dpi=150)
print("\nsaved random_baseline.png and appended to results.md")