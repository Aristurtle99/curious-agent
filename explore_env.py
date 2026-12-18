import gymnasium as gym
import minigrid  # registers the MiniGrid environments with gymnasium
from minigrid.core.constants import OBJECT_TO_IDX, COLOR_TO_IDX

# Build reverse lookups: number -> name (the library gives name -> number)
index_to_object = {}
for object_name, object_index in OBJECT_TO_IDX.items():
    index_to_object[object_index] = object_name

index_to_color = {}
for color_name, color_index in COLOR_TO_IDX.items():
    index_to_color[color_index] = color_name

action_names = ["turn left", "turn right", "forward", "pick up", "drop", "toggle", "done"]

env = gym.make("MiniGrid-DoorKey-5x5-v0")
observation, info = env.reset(seed=0)

print("observation keys:", list(observation.keys()))
print("image shape:", observation["image"].shape)
print("image dtype:", observation["image"].dtype)
print("direction:", observation["direction"])
print("mission:", observation["mission"])
print("action space:", env.action_space)
print("max steps per episode:", env.unwrapped.max_steps)


def print_view(image):
    # image[column][row] in MiniGrid's convention, so loop rows on the outside
    for row in range(7):
        row_text = []
        for column in range(7):
            object_index = image[column][row][0]
            object_name = index_to_object[object_index]
            row_text.append(object_name[:5].ljust(5))
        print(" ".join(row_text))


print("\nWhat the agent sees (agent is bottom-middle, facing up the grid):")
print_view(observation["image"])

for step_number in range(5):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    print(f"\nstep {step_number}: action = {action} ({action_names[action]})")
    print(f"reward = {reward}, terminated = {terminated}, truncated = {truncated}")
    print_view(observation["image"])