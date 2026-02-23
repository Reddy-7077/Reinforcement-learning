"""Adapter to wrap legacy OpenAI Gym envs and expose a Gymnasium-compatible Env.

This avoids SB3's shimmy conversion by presenting a gymnasium.Env directly.
It delegates calls to the underlying gym env and translates reset/step signatures.
"""
from __future__ import annotations

import typing
try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:
    # fall back to gym if gymnasium not installed
    import gym
    from gym import spaces

import numpy as np


class GymnasiumFromGymEnv(gym.Env):
    """Wrap an existing (OpenAI) gym.Env and present a Gymnasium-compatible Env.

    The wrapped env is expected to expose `observation_space` and `action_space`.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, legacy_env):
        self.legacy_env = legacy_env

        # convert observation_space and action_space to gymnasium.spaces equivalents
        obs = legacy_env.observation_space
        act = legacy_env.action_space

        # For Box spaces, use same bounds/shape/dtype
        if isinstance(obs, spaces.Box):
            self.observation_space = spaces.Box(low=obs.low, high=obs.high, shape=obs.shape, dtype=obs.dtype)
        else:
            # fallback: try to copy attributes
            self.observation_space = obs

        if isinstance(act, spaces.Box):
            self.action_space = spaces.Box(low=act.low, high=act.high, shape=act.shape, dtype=act.dtype)
        elif isinstance(act, spaces.Discrete):
            self.action_space = spaces.Discrete(act.n)
        else:
            self.action_space = act

    def reset(self, **kwargs):
        res = self.legacy_env.reset(**kwargs)
        # legacy gym may return obs or (obs, info)
        if isinstance(res, tuple) and len(res) == 2:
            return res  # (obs, info)
        return res, {}

    def step(self, action):
        res = self.legacy_env.step(action)
        # legacy gym returns (obs, reward, done, info)
        if isinstance(res, tuple):
            if len(res) == 4:
                obs, reward, done, info = res
                # map to (obs, reward, terminated, truncated, info)
                return obs, reward, done, False, info
            elif len(res) == 5:
                return res
        # fallback: raise
        raise RuntimeError("Unexpected step return from legacy env")

    def render(self, mode="human"):
        return self.legacy_env.render(mode=mode)

    def close(self):
        return self.legacy_env.close()

    @property
    def unwrapped(self):
        return self.legacy_env

    def __getattr__(self, name):
        # Proxy attribute access to the underlying legacy env when possible
        # This allows access to helper methods like `get_profit_history` provided
        # by wrappers such as ProfitTrackingWrapper.
        try:
            return getattr(self.legacy_env, name)
        except AttributeError:
            raise
