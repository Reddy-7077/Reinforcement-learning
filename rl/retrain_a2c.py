import os
from stable_baselines3 import A2C

from train_agents import make_env, validate_agent

CSV_PATH = os.path.join('data', 'HDFCBANK.csv')
OUT_MODEL = os.path.join('models', 'HDFCBANK_A2C_retrain.zip')
TIMESTEPS = int(os.environ.get('TIMESTEPS', 200000))  # default 200k for quick test

print('CSV:', CSV_PATH)
print('Saving model to:', OUT_MODEL)
print('Timesteps:', TIMESTEPS)

env = make_env(CSV_PATH)

model = A2C('MlpPolicy', env, verbose=1)
model.learn(total_timesteps=TIMESTEPS)
model.save(OUT_MODEL)

# Evaluate on a fresh env
val_env = make_env(CSV_PATH)
sharpe, prof = validate_agent(model, val_env)
print('\nValidation Sharpe:', sharpe)
print('Profit history length:', len(prof))
print('Last profits (tail):', prof[-10:])
