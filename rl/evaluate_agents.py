import gymnasium as gym
import pandas as pd
import numpy as np
from stable_baselines3 import A2C, PPO, DQN

from profit_wrapper import ProfitTrackingWrapper
from sharpe_utils import safe_sharpe
from improved_reward_env import ImprovedStocksEnv
from ensemble import compute_ensemble_action

def make_env(csv_path):
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df.set_index("Date", inplace=True)

    env = ImprovedStocksEnv(
        df=df,
        window_size=10,
        frame_bound=(10, len(df))
    )
    return ProfitTrackingWrapper(env)

def evaluate(stock):
    print(f"\n=== Evaluating {stock} ===")

    env = make_env(f"data/{stock}.csv")

    models = {
        "A2C": A2C.load(f"models/{stock}_A2C.zip"),
        "PPO": PPO.load(f"models/{stock}_PPO.zip"),
        "DQN": DQN.load(f"models/{stock}_DQN.zip")
    }

    sharpes = []
    histories = {}

    # run validation
    for name, model in models.items():
        obs, info = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        prof = env.get_profit_history()
        sharpe = safe_sharpe(prof)
        sharpes.append(sharpe)
        histories[name] = prof

        print(f"{name} Sharpe: {sharpe:.4f}")

    # ensemble
    obs, info = env.reset()
    done = False

    while not done:
        actions = [model.predict(obs)[0] for model in models.values()]
        ensembled_action = compute_ensemble_action(actions, sharpes)
        obs, reward, terminated, truncated, info = env.step(ensembled_action)
        done = terminated or truncated

    ens_prof = env.get_profit_history()
    ens_sharpe = safe_sharpe(ens_prof)

    print(f"Ensemble Sharpe: {ens_sharpe:.4f}")

if __name__ == "__main__":
    for stock in ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK"]:
        evaluate(stock)
