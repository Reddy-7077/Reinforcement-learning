import os
import numpy as np
import pandas as pd

from stable_baselines3 import A2C, PPO, DQN

MODEL_NAME = os.environ.get('MODEL', 'HDFCBANK_DQN')
MODEL_PATH = os.path.join('models', MODEL_NAME + '.zip')
CSV_PATH = os.path.join('data', 'HDFCBANK.csv')

print('Model path:', MODEL_PATH)
print('CSV path:', CSV_PATH)

# load model class by suffix
if MODEL_NAME.endswith('_A2C'):
    cls = A2C
elif MODEL_NAME.endswith('_PPO'):
    cls = PPO
elif MODEL_NAME.endswith('_DQN'):
    cls = DQN
else:
    raise SystemExit('Unknown model type')

model = cls.load(MODEL_PATH)
print('Loaded model:', model)

from train_agents import make_env

env = make_env(CSV_PATH)
print('Env action_space:', env.action_space)
print('Env observation_space:', env.observation_space)

res = env.reset()
if isinstance(res, tuple):
    obs, info = res
else:
    obs, info = res, {}

print('Initial obs shape:', np.array(obs).shape)

for step in range(30):
    action, _ = model.predict(np.array(obs, dtype=float), deterministic=True)
    print(f'step {step}: action={action} type={type(action)}')
    step_out = env.step(action)
    print('  step_out len:', len(step_out))
    if len(step_out) == 5:
        obs, reward, terminated, truncated, info = step_out
    else:
        obs, reward, done, info = step_out
        terminated, truncated = done, False
    print('  obs shape after step:', np.array(obs).shape)
    pos = info.get('position') or getattr(getattr(env, 'unwrapped', env), 'position', None)
    print('  info.position:', pos)
    if terminated or truncated:
        print('terminated at step', step)
        break

# Print profit history if available
try:
    prof = env.get_profit_history()
    print('profit_history len:', len(prof), 'last:', prof[-5:])
except Exception as e:
    print('Could not get profit history:', e)

print('Done')
