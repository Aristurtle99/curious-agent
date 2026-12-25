# ============================================================================
# ppo_curious.py — PPO + ONLINE JEPA SURPRISE AS A CURIOSITY REWARD
#
# This is ppo_minigrid.py (plain PPO) with the Phase 1 JEPA bolted on.
# The JEPA measures how surprised it is by each move, and that surprise is
# PAID to the agent, but only on moves that show something new (memory.py):
# total reward = goal reward + beta * bonus / typical bonus (Part 15b). PPO
# learns from the total. With beta = 0 this is plain PPO.
# The JEPA is no longer frozen: it keeps training on the agent's own moves
# every iteration (Part 19b). That did NOT make spinning boring: with no
# memory of its own, the JEPA finds every turn a fresh guess. The episodic
# memory (memory.py) fixes that: a move is only paid if it shows a new look.
# Success rate (Part 15) still counts only the real goal reward.
#
# Every place the JEPA is inserted is tagged [JEPA] below:
#   Part 1   import JEPA
#   Part 2   jepa_checkpoint path, beta (weight of the surprise reward),
#            jepa_learning_rate, jepa_minibatches
#   Part 8   load the Phase 1 JEPA as the starting point
#   Part 9   run name records the JEPA pay, the TV and beta
#   Part 10  a separate Adam optimiser for the JEPA, and the running
#            average used for typical surprise
#   Part 11  five extra tables: real_next_observations, surprises,
#            naive_surprises, view_changed, episode_ended
#   Part 14d compute surprise for the move just made (after envs.step)
#            and store the real next obs for JEPA training
#   Part 15b bonuses = surprises on moves with a new look, 0 on the rest;
#            total_rewards = rewards + beta * bonuses / typical surprise
#   Part 16  GAE uses total_rewards instead of rewards
#   Part 19b train the JEPA on this rollout's moves, then EMA update
#   Part 21  log surprise, turn share, surprise of a turn, typical
#            surprise and JEPA spread; print "surprise:" and "turns:" lines
# Everything else (network, PPO loss, PPO update) is unchanged.
# ============================================================================


# ============================================================================
# PART 1 — IMPORTS
# gymnasium + minigrid build the environments, torch builds and trains the
# agent's network, numpy does bookkeeping, SummaryWriter logs to TensorBoard.
# [JEPA] New import: JEPA, our Phase 1 world model, used to measure surprise.
# ============================================================================
import argparse
import os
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
from models.jepa import JEPA
from memory import MemoryWrapper
from noisy_tv import NoisyTVWrapper


# ============================================================================
# PART 2 — HYPERPARAMETERS
# All the settings in one place: which env, how long to train, how many
# parallel envs, and PPO's knobs (gamma, lambda, clip, loss weights).
# [JEPA] New field: jepa_checkpoint, the trained JEPA that Part 8 loads.
# ============================================================================
@dataclass
class Args:
    env_id: str  = "MiniGrid-MultiRoom-N4-S5-v1"
    seed: int = 1
    total_timesteps : int = 600_000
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
    jepa_checkpoint: str = "checkpoints/jepa.pt"
    beta: float = 0.02         # how much the steady surprise pay counts next to the goal reward (0 = plain PPO)
    jepa_learning_rate: float = 3e-4   # how fast the JEPA keeps learning
    jepa_minibatches: int = 4          # JEPA training steps per iteration (256 moves each)
    use_jepa_pay: bool = True
    tv_on: bool = True


# ============================================================================
# PART 3 — ENVIRONMENT FACTORY
# Returns a function that builds one env, because SyncVectorEnv (Part 10)
# wants a list of builders rather than ready-made envs. ImgObsWrapper drops
# the text mission, so an observation is just the 7x7x3 grid image.
# ============================================================================
def make_env(env_id, seed_offset, tv_on):
    def build_one_env():
        env = gym.make(env_id)
        if tv_on:
            env = NoisyTVWrapper(env)
        env = ImgObsWrapper(env)
        env = MemoryWrapper(env)
        return env
    return build_one_env


# ============================================================================
# PART 4 — WEIGHT INITIALISATION HELPER
# Gives a layer orthogonal weights (with a chosen scale) and a constant bias,
# then returns it. Every layer in Part 5 goes through this.
# ============================================================================
def layer_init(layer, std=np.sqrt(2), bias_const = 0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


# ============================================================================
# PART 5 — ACTOR-CRITIC NETWORK: THE LAYERS
#   features : CNN that turns the 7x7x3 grid into a 64-number vector
#   actor    : 64 -> one logit per action (the policy)
#   critic   : 64 -> one number, the value estimate V(s)
# The actor's last layer uses std=0.01 so all actions start out almost
# equally likely; the critic's uses std=1.0.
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
    # The env gives (batch, H, W, C) uint8, but Conv2d wants (batch, C, H, W)
    # float. This converts and permutes, then runs the CNN body.
    # ========================================================================
    def extract_features(self, observation):
        observation = observation.float()
        observation = observation.permute(0,3,1,2)
        return self.features(observation)

    # ========================================================================
    # PART 7 — THE TWO WAYS TO QUERY THE AGENT
    # get_value: critic only. Used in Part 16 to get V of the state after
    #   the last collected step.
    # get_action_and_value: actor + critic. With action=None it samples a
    #   new action (rollout, Part 14). Given an action, it scores that stored
    #   action under the current policy (PPO update, Part 18).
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
    # PART 8 — DERIVED SIZES, JEPA LOADING, SEEDING
    # batch_size = transitions collected per iteration (num_envs * num_steps),
    # cut into minibatches in Part 18. num_iters = how many collect-then-learn
    # cycles fit in total_timesteps. Seeds make runs reproducible.
    # [JEPA] Loads the Phase 1 JEPA from its checkpoint as a starting point
    # and calls eval(). It is NOT frozen: it has its own optimiser (Part 10)
    # and keeps training on the agent's moves in Part 19b. surprise() still
    # runs under torch.no_grad(), so measuring surprise during the rollout
    # never builds gradients; only jepa.loss() in Part 19b does.
    # ========================================================================
    args = Args()

    # Let the terminal override three settings, for example:
    #   python ppo_curious.py --seed 100 --jepa off --tv on
    # Anything left out keeps its value from Args.
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=args.seed)
    parser.add_argument("--jepa", choices=["on", "off"], default="on" if args.use_jepa_pay else "off")
    parser.add_argument("--tv", choices=["on", "off"], default="on" if args.tv_on else "off")
    typed = parser.parse_args()
    args.seed = typed.seed
    args.use_jepa_pay = (typed.jepa == "on")
    args.tv_on = (typed.tv == "on")
    batch_size = args.num_envs * args.num_steps
    minibatch_size = batch_size//args.num_minibatches
    num_iters = args.total_timesteps//batch_size

    jepa = JEPA()
    jepa.load_state_dict(torch.load(args.jepa_checkpoint)["model"])
    jepa.eval()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    # ========================================================================
    # PART 9 — TENSORBOARD LOGGER
    # Each run gets its own folder under runs/ so runs can be compared.
    # Parts 15, 20 and 21 write scalars here.
    # The name records whether the JEPA pays, whether the TV is on, and beta,
    # so different setups don't get mixed up.
    # ========================================================================
    run_name = f"curious_memory_jepa{args.use_jepa_pay}_tv{args.tv_on}_beta{args.beta}__{args.env_id}__clip{args.use_clipping}__seed{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    watch_folder = f"checkpoints/watch/{run_name}"
    os.makedirs(watch_folder, exist_ok=True)

    # ========================================================================
    # PART 10 — VECTORISED ENVS, AGENT, OPTIMISER
    # Builds num_envs copies of the env (Part 3) that step together.
    # SAME_STEP autoreset: when an episode ends, that env resets in the same
    # step, so the returned obs is already the first obs of the NEXT episode
    # and the real last obs is put in infos["final_obs"] (Part 14d needs this).
    # Then builds the network (Part 5) and Adam to train it.
    # ========================================================================
    environment_builders = []
    for env_index in range(args.num_envs):
        environment_builders.append(make_env(args.env_id, env_index, args.tv_on))
    envs = gym.vector.SyncVectorEnv(environment_builders,autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)

    num_actions = envs.single_action_space.n
    observation_shape = envs.single_observation_space.shape

    agent = Agent(num_actions).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # [JEPA] The JEPA gets its own optimiser, separate from PPO's. The target
    # encoder is left out: it only moves through the EMA update.
    jepa_optimizer = optim.Adam([p for p in jepa.parameters() if p.requires_grad], lr=args.jepa_learning_rate)

    # [CURIOSITY] Running average of the bonus squared (Part 15b). Its square root is the "typical surprise".
    average_squared_surprise = None

    # ========================================================================
    # PART 11 — ROLLOUT STORAGE
    # Tables shaped (num_steps, num_envs): row = time step, column = env.
    # The first six are PPO's: filled in Part 14, used for advantages in
    # Part 16 and training in Parts 17-19.
    # [JEPA] The last five are new curiosity tables, filled in Part 14d.
    # real_next_observations is the real next obs of each move, the answer
    # key for JEPA training (Part 19b). surprises is also paid as reward
    # (Part 15b). The last four are logged in Part 21:
    #   surprises       : JEPA surprise using the true next obs (final_obs fix)
    #   naive_surprises : same, but using the auto-reset obs (no fix)
    #   view_changed    : did the agent's 7x7 view change on this step?
    #   episode_ended   : did the episode end on this step?
    # ========================================================================
    observations = torch.zeros((args.num_steps, args.num_envs)+observation_shape, dtype = torch.uint8)
    actions = torch.zeros((args.num_steps, args.num_envs), dtype=torch.long)
    log_probabilities = torch.zeros((args.num_steps, args.num_envs))
    rewards = torch.zeros((args.num_steps, args.num_envs))
    dones = torch.zeros((args.num_steps, args.num_envs))
    values = torch.zeros((args.num_steps, args.num_envs))

    real_next_observations = torch.zeros((args.num_steps, args.num_envs)+observation_shape, dtype = torch.uint8)
    surprises = torch.zeros((args.num_steps, args.num_envs))
    naive_surprises = torch.zeros((args.num_steps, args.num_envs))
    view_changed = torch.zeros((args.num_steps, args.num_envs), dtype=torch.bool)
    episode_ended = torch.zeros((args.num_steps, args.num_envs), dtype=torch.bool)
    new_looks = torch.zeros((args.num_steps, args.num_envs))
    # ========================================================================
    # PART 12 — FIRST RESET + EPISODE BOOKKEEPING
    # next_observation / next_done carry over from step to step and from one
    # iteration to the next. running_returns / running_lengths keep a
    # per-env episode score, and recent_successes holds a 1/0 per finished
    # episode for the success-rate log.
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
    # Each iteration: collect (Parts 14-15) -> advantages (16) -> flatten (17)
    # -> learn (18-19) -> log (20-21). The learning rate shrinks linearly
    # to 0 over training.
    # ========================================================================
    for iteration in range(1, num_iters+1):
        if args.anneal_lr:
            fraction_remaining = 1.0 -(iteration-1.0)/num_iters
            optimizer.param_groups[0]["lr"] = fraction_remaining*args.learning_rate

        # ====================================================================
        # PART 14a — START OF A ROLLOUT STEP
        # Save the current obs and done flags into the Part 11 tables.
        # ====================================================================
        for step in range(args.num_steps):
            global_step+= args.num_envs
            observations[step] = next_observation
            dones[step] = next_done

            # ================================================================
            # PART 14b — ACT
            # Ask the agent for an action (no gradients: we are only acting).
            # The log-prob saved here is "pi_old", which Part 18 compares
            # against.
            # ================================================================
            with torch.no_grad():
                action, log_probability, entropy, value = agent.get_action_and_value(next_observation)

            actions[step] = action
            log_probabilities[step] = log_probability
            values[step] = value.flatten()

            # ================================================================
            # PART 14c — STEP THE ENVS
            # All envs take their action. done = terminated OR truncated.
            # Store the reward, and the new obs / done become "next" for the
            # following step.
            # ================================================================
            next_observation_array, reward, terminations, truncated, infos = envs.step(action.numpy())
            done_array = np.logical_or(terminations, truncated)

            rewards[step] = torch.tensor(reward, dtype=torch.float32)
            next_observation = torch.tensor(next_observation_array)
            next_done = torch.tensor(done_array, dtype=torch.float32)

            # ================================================================
            # PART 14d — [JEPA] SURPRISE FOR THE MOVE JUST MADE (NEW)
            # Not in ppo_minigrid.py. It has to come AFTER envs.step, because
            # it needs the action taken (14b) and what came back (14c).
            # JEPA sees (obs before the move, action) -> predicts the next
            # obs in latent space; surprise = squared error vs the real one.
            #   surprises       : uses the real next obs (with the fix below)
            #   naive_surprises : uses next_observation as-is (no fix), to
            #                     show how wrong surprise is at episode ends
            #   view_changed    : did the 7x7 view change on this move?
            #   episode_ended   : did the episode end on this move?
            # surprises is paid in Part 15b, but only on moves with a new
            # look (new_looks, below). All four are logged in Part 21.
            # ================================================================
            # CURIOSITY: how surprised is the JEPA by the move we just made?
            # If an episode just ended, next_observation is already the NEXT maze,
            # so swap the real last view back in from infos["final_obs"].
            real_next_array = next_observation_array.copy()
            for env_index in range(args.num_envs):
                if done_array[env_index]:
                    real_next_array[env_index] = infos["final_obs"][env_index]
            real_next = torch.tensor(real_next_array)
            real_next_observations[step] = real_next

            surprises[step] = jepa.surprise(observations[step], action, real_next)
            naive_surprises[step] = jepa.surprise(observations[step], action, next_observation)
            view_changed[step] = (observations[step] != real_next).flatten(1).any(dim=1)
            episode_ended[step] = torch.tensor(done_array)
            for env_index in range(args.num_envs):
                if done_array[env_index]:
                    new_looks[step, env_index] = float(infos["final_info"]["new_look"][env_index])
                else:
                    new_looks[step, env_index] = float(infos["new_look"][env_index])            

            # ================================================================
            # PART 15 — EPISODE BOOKKEEPING
            # Add up reward per env. When an env's episode ends, record a
            # success (MiniGrid only gives reward > 0 on reaching the goal),
            # log the return and length, and reset that env's counters.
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
        # PART 15b — [CURIOSITY] SURPRISE BECOMES PAY
        # Only moves that show a new look are paid (new_looks, from memory.py).
        # With use_jepa_pay on, the bonus is the JEPA's surprise; off, it is 1.
        # Its size drifts during training. To keep the pay on a steady
        # scale, divide by the "typical surprise": the square root of a
        # running average (0.95 old / 0.05 new) of the bonus squared.
        # total reward = goal reward + beta * (bonus / typical surprise).
        # PPO learns from this.
        # ====================================================================
        if args.use_jepa_pay:
            bonuses = surprises*new_looks
        else:
            bonuses = new_looks

        squared_bonus_now = (bonuses ** 2).mean().item()
        if average_squared_surprise is None:
            average_squared_surprise = squared_bonus_now
        else:
            average_squared_surprise = 0.95 * average_squared_surprise + 0.05 * squared_bonus_now
        typical_surprise = np.sqrt(average_squared_surprise) + 1e-8

        steady_surprises = bonuses / typical_surprise
        total_rewards = rewards + args.beta * steady_surprises
        # ====================================================================
        # PART 16 — ADVANTAGES WITH GAE
        # Walk backwards through time. delta = TD error (reward + discounted
        # next value - current value). advantage = delta + discounted future
        # advantages. next_non_terminal = 0 cuts the chain at episode ends.
        # Past the last step, bootstrap from V(next_obs). returns = advantage
        # + value: the targets the critic is trained toward.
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
                delta = total_rewards[t] + args.gamma * value_of_next_state * next_non_terminal - values[t]
                last_advantage = delta + args.gamma * args.gae_lambda * next_non_terminal * last_advantage
                advantages[t] = last_advantage
            returns = advantages + values

        # ====================================================================
        # PART 17 — FLATTEN THE ROLLOUT INTO ONE BATCH
        # (num_steps, num_envs, ...) -> (batch_size, ...). Time order no longer
        # matters (GAE already used it), so Part 18 can shuffle.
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
        # network to get log pi_new, then ratio = pi_new / pi_old.
        # approx_kl and the clip fraction are only for logging. Advantages
        # are normalised to mean 0, std 1 per minibatch.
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
                #   r*A when use_clipping is off. Negated because optimisers
                #   minimise.
                # Value loss: MSE between the critic and Part 16's returns.
                # Entropy bonus: subtracted, so more randomness = lower loss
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
        # PART 19b — [JEPA] THE JEPA LEARNS FROM THE SAME MOVES
        # Pick random groups of 256 moves from this rollout and take one
        # training step on each. Then nudge the target encoder (EMA).
        # ====================================================================
        batch_real_next_observations = real_next_observations.reshape((-1,) + observation_shape)
        jepa_indices = np.random.permutation(batch_size)
        for k in range(args.jepa_minibatches):
            chosen = jepa_indices[k * minibatch_size : (k + 1) * minibatch_size]
            jepa_loss, jepa_stats = jepa.loss(
                batch_observations[chosen],
                batch_actions[chosen],
                batch_real_next_observations[chosen],
            )
            jepa_optimizer.zero_grad()
            jepa_loss.backward()
            jepa_optimizer.step()
            jepa.update_target()

        # ====================================================================
        # PART 20 — PPO LOGGING
        # Success rate over the last 100 finished episodes (Part 15), plus the
        # last minibatch's losses and the mean clip fraction (Parts 18-19),
        # sent to TensorBoard and printed.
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

        # ====================================================================
        # PART 21 — [JEPA] CURIOSITY LOGGING (NEW)
        # Not in ppo_minigrid.py. Surprise is now paid as reward (Part 15b),
        # so this shows what the agent is being paid for.
        # Mean JEPA surprise on steps where the view changed vs stayed the
        # same (a sanity check: changed views should be more surprising).
        # If any episode ended this rollout, also compares surprise at
        # episode ends with the final_obs fix (real) vs without it (naive).
        # Then logs what share of moves were turns.
        # Then back to Part 13. After the loop, close the envs and logger.
        # ====================================================================
        surprise_changed = surprises[view_changed].mean().item()
        surprise_same = surprises[~view_changed].mean().item()
        writer.add_scalar("curiosity/surprise_changed", surprise_changed, global_step)
        writer.add_scalar("curiosity/surprise_same", surprise_same, global_step)
        line = f"         surprise: view changed {surprise_changed:.3f} | view same {surprise_same:.3f}"
        if episode_ended.any():
            end_real = surprises[episode_ended].mean().item()
            end_naive = naive_surprises[episode_ended].mean().item()
            writer.add_scalar("curiosity/episode_end_real", end_real, global_step)
            writer.add_scalar("curiosity/episode_end_naive", end_naive, global_step)
            line += f" | episode ends: real {end_real:.3f}, without fix {end_naive:.3f}"
        print(line)

        # [CURIOSITY] what is the agent doing with its moves?
        turn_share = (actions <= 1).float().mean().item()      # actions 0 and 1 are the two turns
        writer.add_scalar("curiosity/turn_share", turn_share, global_step)
        turn_surprise = surprises[actions <= 1].mean().item()  # raw surprise of a turn: is spinning getting boring?
        writer.add_scalar("curiosity/turn_surprise", turn_surprise, global_step)
        writer.add_scalar("curiosity/typical_surprise", typical_surprise, global_step)
        writer.add_scalar("jepa/spread", jepa_stats["mean_std"], global_step)
        print(f"         turns: {turn_share:.0%} of moves | surprise of a turn {turn_surprise:.3f} | "
              f"typical surprise {typical_surprise:.3f} | JEPA spread {jepa_stats['mean_std']:.2f}")
        new_look_share = new_looks.mean().item()
        writer.add_scalar("curiosity/new_look_share", new_look_share, global_step)
        print(f"         moves that showed something new: {new_look_share:.0%}")

        objects_in_view = observations[:, :, :, :, 0]
        tv_in_view = ((objects_in_view >= 5) & (objects_in_view <= 7)).flatten(2).any(dim=2)
        tv_share = tv_in_view.float().mean().item()
        writer.add_scalar("curiosity/tv_share", tv_share, global_step)
        print(f"         TV in view: {tv_share:.0%} of moves")

        # [WATCH] save a copy of the agent after every iteration, for watch_agent.py
        # Written under a temporary name first, so the viewer never opens a half-written file.
        snapshot = {
            "agent": agent.state_dict(),
            "iteration": iteration,
            "num_iters": num_iters,
            "steps": global_step,
            "success_rate": float(success_rate),
            "env_id": args.env_id,
            "tv_on": args.tv_on,
        }
        torch.save(snapshot, f"{watch_folder}/unfinished.tmp")
        os.replace(f"{watch_folder}/unfinished.tmp", f"{watch_folder}/iter_{iteration:04d}.pt")

    envs.close()
    writer.close()
