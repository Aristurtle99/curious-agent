import gymnasium as gym
import minigrid
from minigrid.wrappers import ImgObsWrapper
import torch

from ppo_minigrid import Agent

env = ImgObsWrapper(gym.make("MiniGrid-DoorKey-5x5-v0"))
observation, info = env.reset(seed=0)
print("single observation:", observation.shape, observation.dtype)

agent = Agent(num_actions=7)

number_of_parameters = 0
for parameter in agent.parameters():
    number_of_parameters += parameter.numel()
print("number of parameters:", number_of_parameters)

batch = torch.tensor(observation).unsqueeze(0)   # add a batch dimension: (1, 7, 7, 3)
features = agent.extract_features(batch)
print("features shape:", tuple(features.shape))

action, log_probability, entropy, value = agent.get_action_and_value(batch)
print("action:", action.item())
print("log probability:", round(log_probability.item(), 4))
print("entropy:", round(entropy.item(), 4))
print("value:", round(value.item(), 4))