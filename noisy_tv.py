import gymnasium as gym
import numpy as np
from minigrid.core.constants import COLORS, IDX_TO_COLOR
from minigrid.core.world_object import Wall

class Screen(Wall):
    def __init__(self):
        super().__init__()
        self.picture = (5,0,0)

    def encode(self):
        return self.picture

    def render(self, img):
        colour_name = IDX_TO_COLOR[self.picture[1]]
        img[:, :] = COLORS[colour_name]

class NoisyTVWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.tv_random = np.random.default_rng()
        self.screens = []

    def place_tv(self):
        maze = self.env.unwrapped
        maze = self.env.unwrapped
        left, top = maze.rooms[0].top
        width, height = maze.rooms[0].size
        right = left + width - 1
        bottom = top + height - 1
        walls = [
                    [(x, top) for x in range(left + 1, right)],
                    [(x, bottom) for x in range(left + 1, right)],
                    [(left, y) for y in range(top + 1, bottom)],
                    [(right, y) for y in range(top + 1, bottom)],
                ]
        self.tv_random.shuffle(walls)
        for wall in walls:
            has_door = any(maze.grid.get(x,y).type=="door" for x,y in wall)
            if not has_door:
                break
        self.screens = []
        for x,y in wall:
            screen = Screen()
            maze.grid.set(x,y,screen)
            self.screens.append(screen)

    def change_picture(self):
        for screen in self.screens:
            object_code = self.tv_random.integers(5, 8)
            colour_code = self.tv_random.integers(0, 6)
            state_code = self.tv_random.integers(0, 3)
            screen.picture = (int(object_code), int(colour_code), int(state_code))   

    def reset(self, **kwargs):
        view, info = self.env.reset(**kwargs)
        if kwargs.get("seed") is not None:
            self.tv_random = np.random.default_rng(kwargs["seed"])
        self.place_tv()
        self.change_picture()
        view = self.env.unwrapped.gen_obs()
        return view, info

    def step(self, action):
        self.change_picture()
        return self.env.step(action)


if __name__ == "__main__":
    import minigrid
    from minigrid.wrappers import ImgObsWrapper
    from memory import MemoryWrapper

    for tv_on in [False, True]:
        env = gym.make("MiniGrid-MultiRoom-N4-S5-v1")
        if tv_on:
            env = NoisyTVWrapper(env)
        env = MemoryWrapper(ImgObsWrapper(env))
        env.reset(seed=2)

        paid_moves = 0
        for move in range(50):
            view, reward, terminated, truncated, info = env.step(6)
            if info["new_look"]:
                paid_moves += 1
        print(f"TV on = {tv_on}: standing still showed something new on {paid_moves} of 50 moves")           

