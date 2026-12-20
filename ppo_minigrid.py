# ============================================================================
# PART 1 — IMPORTS
# Tools used by every later part: gymnasium + minigrid build the environments
# (Parts 3, 10), torch builds and trains the network (Parts 4-7, 18-19),
# numpy does bookkeeping, SummaryWriter logs to TensorBoard (Parts 9, 15, 20).
# ============================================================================
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import minigrid
from minigrid.wrappers import ImgObsWrapper
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter


# ============================================================================
# PART 2 — HYPERPARAMETERS
# One place for every knob. Part 8 reads these to work out batch sizes and
# Parts 13-20 read them inside the training loop.
# ============================================================================
@dataclass
class Args:
    env_id: str  = "MiniGrid-MultiRoom-N4-S5-v0"
    seed: int = 1
    total_timesteps : int = 300_000
    num_envs: int = 16
    num_steps : int = 128
    learning_rate: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    update_epochs: int = 4
    num_minibatches: int = 8
    clip_coef: float = 0.2
    use_clipping: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5


# ============================================================================
# PART 3 — ENVIRONMENT FACTORY
# Returns a *function* that builds one environment (not the env itself),
# because SyncVectorEnv in Part 10 wants a list of builders. ImgObsWrapper
# drops the text mission so the observation is just the 7x7x3 image grid.
# ============================================================================
def make_env(env_id, seed_offset):
    def build_one_env():
        env =gym.make(env_id)
        env = ImgObsWrapper(env)
        return env
    return build_one_env


# ============================================================================
# PART 4 — WEIGHT INITIALISATION HELPER
# Wraps a layer, gives it orthogonal weights with a chosen scale and a
# constant bias, and hands it back. Used for every layer in Part 5.
# ============================================================================
def layer_init(layer, std=np.sqrt(2), bias_const = 0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


# ============================================================================
# PART 5 — ACTOR-CRITIC NETWORK: THE LAYERS
# Three pieces sharing one body:
#   features : CNN that turns the grid image into a 64-number vector
#   actor    : 64 -> one logit per action (the policy)
#   critic   : 64 -> one number (the value estimate V(s))
# Parts 6-7 define how an observation flows through these.
# ============================================================================
class Agent(nn.Module):
    def __init__(self, num_actions):
        super().__init__()
        self.features = nn.Sequential(
            layer_init(nn.Conv2d(in_channels=3, out_channels=16, kernel_size=2)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            layer_init(nn.Conv2d(in_channels=16, out_channels=32, kernel_size=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(in_channels=32, out_channels=64, kernel_size=2)),
            nn.ReLU(),
            nn.Flatten(),
    )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(in_features=64, out_features=64)),
            nn.Tanh(),
            layer_init(nn.Linear(in_features=64, out_features=num_actions), std=0.01),

        )
        self.critic = nn.Sequential(
            layer_init(nn.Linear(in_features=64, out_features=64)),
            nn.Tanh(),
            layer_init(nn.Linear(in_features=64, out_features=1), std=1.0),
        )

    # ========================================================================
    # PART 6 — SHARED FEATURE EXTRACTION
    # Env gives (batch, H, W, C) uint8; Conv2d wants (batch, C, H, W) float.
    # Both methods in Part 7 call this first.
    # ========================================================================
    def extract_features(self, observation):
        observation = observation.float()
        observation = observation.permute(0,3,1,2)
        return self.features(observation)

    # ========================================================================
    # PART 7 — THE TWO WAYS TO QUERY THE AGENT
    # get_value: critic only, used once per iteration in Part 16 to
    #   bootstrap the value of the state after the last collected step.
    # get_action_and_value: actor + critic. With action=None it samples a
    #   new action (rollout, Part 14). With an action given it scores that
    #   stored action under the current policy (PPO update, Part 18).
    # ========================================================================
    def get_value(self, observation):
        features = self.extract_features(observation)
        return self.critic(features)

    def get_action_and_value(self, observation, action=None):
        features = self.extract_features(observation)
        logits = self.actor(features)
        probability_distribution = Categorical(logits=logits)
        if action is None:
            action = probability_distribution.sample()
        log_probability = probability_distribution.log_prob(action)
        entropy = probability_distribution.entropy()
        value = self.critic(features)
        return action, log_probability, entropy, value


if __name__ == "__main__":
    # ========================================================================
    # PART 8 — DERIVED SIZES + SEEDING
    # One iteration collects num_envs * num_steps transitions (the batch),
    # which Part 18 cuts into minibatches. num_iters = how many
    # collect-then-learn cycles fit in total_timesteps. Seeds make runs
    # reproducible.
    # ========================================================================
    args = Args()
    batch_size = args.num_envs * args.num_steps
    minibatch_size = batch_size//args.num_minibatches
    num_iters = args.total_timesteps//batch_size

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    # ========================================================================
    # PART 9 — TENSORBOARD LOGGER
    # Each run gets its own folder under runs/, so you can compare runs
    # (e.g. clip on vs off). Parts 15 and 19 write scalars here.
    # ========================================================================
    run_name = f"{args.env_id}__clip{args.use_clipping}__seed{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")

    # ========================================================================
    # PART 10 — VECTORISED ENVS, AGENT, OPTIMISER
    # Builds num_envs copies of the env using Part 3, all stepping together.
    # SAME_STEP autoreset: when an episode ends, the env resets in that same
    # step, so the returned obs is already the first obs of the next episode.
    # Then it builds the network (Part 5) and Adam to train it.
    # ========================================================================
    environment_builders = []
    for env_index in range(args.num_envs):
        environment_builders.append(make_env(args.env_id, env_index))
    envs = gym.vector.SyncVectorEnv(environment_builders,autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)

    num_actions = envs.single_action_space.n
    observation_shape = envs.single_observation_space.shape

    agent = Agent(num_actions).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # ========================================================================
    # PART 11 — ROLLOUT STORAGE
    # Tables shaped (num_steps, num_envs): row = time step, column = env.
    # Part 14 fills them, Part 16 reads them to compute advantages, and
    # Part 17 flattens them for training.
    # ========================================================================
    observations = torch.zeros((args.num_steps, args.num_envs)+observation_shape, dtype = torch.uint8)
    actions = torch.zeros((args.num_steps, args.num_envs), dtype=torch.long)
    log_probabilities = torch.zeros((args.num_steps, args.num_envs))
    rewards = torch.zeros((args.num_steps, args.num_envs))
    dones = torch.zeros((args.num_steps, args.num_envs))
    values = torch.zeros((args.num_steps, args.num_envs))

    # ========================================================================
    # PART 12 — FIRST RESET + EPISODE BOOKKEEPING
    # next_observation / next_done are carried from step to step and from
    # one iteration to the next. running_* and recent_successes keep a
    # per-env episode score (Part 15) for the success-rate log (Part 19).
    # ========================================================================
    global_step=0
    start_time = time.time()
    next_observation_array, info = envs.reset(seed=args.seed)
    next_observation = torch.tensor(next_observation_array)
    next_done = torch.zeros(args.num_envs)

    running_returns = np.zeros(args.num_envs)
    running_lengths = np.zeros(args.num_envs, dtype = int)
    recent_successes = []

    # ========================================================================
    # PART 13 — OUTER LOOP + LEARNING-RATE ANNEALING
    # Each iteration: collect (Parts 14-15) -> compute advantages (16) ->
    # learn (17-18) -> log (19). LR shrinks linearly to 0 over training.
    # ========================================================================
    for iteration in range(1, num_iters+1):
        if args.anneal_lr:
            fraction_remaining = 1.0 -(iteration-1.0)/num_iters
            optimizer.param_groups[0]["lr"] = fraction_remaining*args.learning_rate

        # ====================================================================
        # PART 14 — COLLECT A ROLLOUT
        # For num_steps steps: save the current obs, ask the agent for an
        # action (no gradients, just acting), step all envs, and save what
        # came back into the Part 11 tables. The log-prob saved here is
        # "pi_old", which Part 18 compares against.
        # ====================================================================
        for step in range(args.num_steps):
            global_step+= args.num_envs
            observations[step] = next_observation
            dones[step] = next_done

            with torch.no_grad():
                action, log_probability, entropy, value = agent.get_action_and_value(next_observation)

            actions[step] = action
            log_probabilities[step] = log_probability
            values[step] = value.flatten()

            next_observation_array, reward, terminations, truncated, infos = envs.step(action.numpy())
            done_array = np.logical_or(terminations, truncated)

            rewards[step] = torch.tensor(reward, dtype=torch.float32)
            next_observation = torch.tensor(next_observation_array)
            next_done = torch.tensor(done_array, dtype=torch.float32)

            # ================================================================
            # PART 15 — EPISODE BOOKKEEPING
            # Add up reward per env. When an env's episode ends, record a
            # success (MiniGrid only gives reward > 0 on reaching the goal),
            # log return/length, and reset that env's counters.
            # ================================================================
            running_returns+=reward
            running_lengths+=1

            for env_index in range(args.num_envs):
                if done_array[env_index]:
                    episode_return = running_returns[env_index]
                    if episode_return>0:
                         recent_successes.append(1.0)
                    else:
                        recent_successes.append(0.0)
                    writer.add_scalar("charts/episode_return", episode_return, global_step)
                    writer.add_scalar("charts/episode_length",running_lengths[env_index],global_step)
                    running_returns[env_index] = 0.0
                    running_lengths[env_index] = 0

        # ====================================================================
        # PART 16 — ADVANTAGES WITH GAE
        # Walk backwards through time. delta = TD error (one-step surprise),
        # advantage = delta + discounted future advantages. next_non_terminal
        # = 0 cuts the chain at episode ends. Bootstraps from V(next_obs)
        # (Part 7 get_value) past the last step. returns = targets the critic
        # is trained toward in Part 18.
        # ====================================================================
        with torch.no_grad():
            next_value = agent.get_value(next_observation).flatten()
            advantages = torch.zeros_like(rewards)
            last_advantage = torch.zeros(args.num_envs)
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    next_non_terminal = 1.0 - next_done
                    value_of_next_state = next_value
                else:
                    next_non_terminal = 1.0 - dones[t + 1]
                    value_of_next_state = values[t + 1]
                delta = rewards[t] + args.gamma * value_of_next_state * next_non_terminal - values[t]
                last_advantage = delta + args.gamma * args.gae_lambda * next_non_terminal * last_advantage
                advantages[t] = last_advantage
            returns = advantages + values

        # ====================================================================
        # PART 17 — FLATTEN THE ROLLOUT INTO ONE BATCH
        # (num_steps, num_envs, ...) -> (batch_size, ...). Time order no
        # longer matters (GAE already used it), so Part 18 can shuffle.
        # ====================================================================
        batch_observations = observations.reshape((-1,) + observation_shape)
        batch_actions = actions.reshape(-1)
        batch_log_probabilities = log_probabilities.reshape(-1)
        batch_advantages = advantages.reshape(-1)
        batch_returns = returns.reshape(-1)

        # ====================================================================
        # PART 18 — PPO UPDATE: RE-SCORE, RATIO, NORMALISE
        # update_epochs passes over the same batch, shuffled into minibatches.
        # For each minibatch, re-score the stored actions under the CURRENT
        # network to get log pi_new, then ratio = pi_new / pi_old. The
        # approx_kl and clip fraction are only for logging. Advantages are
        # normalised to mean 0, std 1 per minibatch.
        # ====================================================================
        batch_indices = np.arange(batch_size)
        clip_fractions = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(batch_indices)
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                minibatch_indices = batch_indices[start:end]

                _, new_log_probability, entropy, new_value = agent.get_action_and_value(
                    batch_observations[minibatch_indices],
                    batch_actions[minibatch_indices],
                )
                log_ratio = new_log_probability - batch_log_probabilities[minibatch_indices]
                ratio = log_ratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    fraction_clipped = ((ratio - 1.0).abs() > args.clip_coef).float().mean().item()
                    clip_fractions.append(fraction_clipped)

                minibatch_advantages = batch_advantages[minibatch_indices]
                minibatch_advantages = (minibatch_advantages - minibatch_advantages.mean()) / (minibatch_advantages.std() + 1e-8)

                # ============================================================
                # PART 19 — LOSSES + GRADIENT STEP
                # Policy loss: clipped surrogate min(r*A, clip(r)*A), or plain
                #   r*A when use_clipping is off (the ablation). Negated
                #   because optimisers minimise.
                # Value loss: MSE between critic and Part 16's returns.
                # Entropy bonus: subtracted, so higher entropy = lower loss
                #   (keeps the agent exploring).
                # Then backprop, clip the gradient norm, and step Adam.
                # ============================================================
                unclipped_objective = ratio * minibatch_advantages
                if args.use_clipping:
                    clipped_ratio = torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    clipped_objective = clipped_ratio * minibatch_advantages
                    policy_objective = torch.min(unclipped_objective, clipped_objective)
                else:
                    policy_objective = unclipped_objective
                policy_loss = -policy_objective.mean()

                new_value = new_value.flatten()
                value_loss = 0.5 * ((new_value - batch_returns[minibatch_indices]) ** 2).mean()

                entropy_bonus = entropy.mean()

                loss = policy_loss - args.ent_coef * entropy_bonus + args.vf_coef * value_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

        # ====================================================================
        # PART 20 — PER-ITERATION LOGGING
        # Success rate over the last 100 finished episodes (from Part 15),
        # plus the last minibatch's losses and the mean clip fraction (from
        # Parts 18-19), sent to TensorBoard and printed. Then back to Part 13
        # for the next iteration. After the loop, close everything.
        # ====================================================================
        last_100_episodes = recent_successes[-100:]
        if len(last_100_episodes) > 0:
            success_rate = np.mean(last_100_episodes)
        else:
            success_rate = 0.0
        steps_per_second = int(global_step / (time.time() - start_time))
        mean_clip_fraction = np.mean(clip_fractions)

        writer.add_scalar("charts/success_rate_last_100", success_rate, global_step)
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/policy_loss", policy_loss.item(), global_step)
        writer.add_scalar("losses/value_loss", value_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_bonus.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clip_fraction", mean_clip_fraction, global_step)

        print(f"iter {iteration:3d}/{num_iters} | steps {global_step:7d} | "
              f"episodes {len(recent_successes):5d} | success(last 100) {success_rate:.2f} | "
              f"entropy {entropy_bonus.item():.3f} | value loss {value_loss.item():.4f} | "
              f"clip frac {mean_clip_fraction:.3f} | {steps_per_second} steps/s")

    envs.close()
    writer.close()
