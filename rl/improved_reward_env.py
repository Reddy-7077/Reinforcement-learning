import gymnasium as gym
import numpy as np
import pandas as pd
from gym_anytrading.envs import StocksEnv

class ImprovedStocksEnv(StocksEnv):

    def _process_data(self):
        # fetch raw df
        df = self.df.copy()

        # add engineered features
        df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
        df["volatility"] = df["log_return"].rolling(5).std().fillna(0)
        df["momentum"] = df["Close"] / df["Close"].shift(3)
        df["range"] = df["High"] - df["Low"]

        # select features
        self.features = df[["Close", "log_return", "volatility", "momentum", "range"]].fillna(0)

        start = self.frame_bound[0] - self.window_size
        end = self.frame_bound[1]

        prices = df["Close"].to_numpy()[start:end]
        signal_features = self.features.to_numpy()[start:end]

        return prices, signal_features

    def _calculate_reward(self, action):
        # reward = log return (PPO recommended)
        price_now = self.prices[self._current_tick]
        price_prev = self.prices[self._current_tick - 1]
        reward = np.log(price_now / price_prev)
        return reward
