import gymnasium as gym
import numpy as np

class ProfitTrackingWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.profit_history = []

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.profit_history = [1.0]  # starting wealth
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # append total profit each step
        if "total_profit" in info:
            self.profit_history.append(info["total_profit"])
        else:
            try:
                self.profit_history.append(self.env.unwrapped._total_profit)
            except:
                self.profit_history.append(self.profit_history[-1])

        return obs, reward, terminated, truncated, info

    def get_profit_history(self):
        return np.array(self.profit_history, dtype=float)
