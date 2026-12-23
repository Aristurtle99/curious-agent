import gymnasium as gym


class MemoryWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.memory = set()
    def remember(self, view):
        maze = self.env.unwrapped
        agent_x, agent_y = maze.agent_pos
        ahead_x, ahead_y = maze.dir_vec
        right_x, right_y = maze.right_vec

        found_new = False
        for col in range(7):
            for row in range(7):
                object_code, colour_code, state_code = view[col,row]
                if object_code == 0:
                    continue
                if col == 3 and row == 6:
                    continue
                steps_ahead = 6 - row
                steps_right = col - 3
                x = agent_x + steps_ahead * ahead_x + steps_right * right_x
                y = agent_y + steps_ahead * ahead_y + steps_right * right_y

                look = (int(x), int(y), int(object_code), int(colour_code), int(state_code))
                if look not in self.memory:
                    self.memory.add(look)
                    found_new = True
        return found_new
    def reset(self, **kwargs):
        view, info = self.env.reset(**kwargs)
        self.memory = set()
        self.remember(view)
        info["new_look"] = False
        return view, info

    def step(self, action):
        view, reward, terminated, truncated, info = self.env.step(action)
        info["new_look"] = self.remember(view)
        return view, reward, terminated, truncated, info

if __name__ == "__main__":
    import minigrid 
    from minigrid.wrappers import ImgObsWrapper

    env = MemoryWrapper(ImgObsWrapper(gym.make("MiniGrid-MultiRoom-N4-S5-v1")))
    env.reset(seed=1)
    for turn in range(1, 9):
        view, reward, terminated, truncated, info = env.step(0)
        print(f"left turn {turn}: new look = {info['new_look']}, looks in memory = {len(env.memory)}")