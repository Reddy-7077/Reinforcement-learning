# train_agents.py
import os
import gymnasium as gym
import pandas as pd
from stable_baselines3 import A2C, PPO, DQN

from profit_wrapper import ProfitTrackingWrapper
from sharpe_utils import safe_sharpe
from improved_reward_env import ImprovedStocksEnv
from gymnasium_adapter import GymnasiumFromGymEnv

WINDOW_SIZE = 10


# ---------------------------------------------------------
# MAKE ENVIRONMENT DIRECTLY FROM A DATAFRAME
# (Used by Streamlit + Also internally for training)
# ---------------------------------------------------------
def make_env_from_df(df, window_size=WINDOW_SIZE, frame_bound=None):
    """
    Build the RL trading environment from a DataFrame.
    Ensures identical preprocessing for training + replay.
    """
    if frame_bound is None:
        frame_bound = (window_size, len(df))

    df_local = df.copy()
    df_local["Date"] = pd.to_datetime(df_local["Date"])
    df_local.set_index("Date", inplace=True)

    env = ImprovedStocksEnv(
        df=df_local,
        window_size=window_size,
        frame_bound=frame_bound
    )
    env = ProfitTrackingWrapper(env)

    # Wrap legacy Gym into Gymnasium wrapper
    try:
        env = GymnasiumFromGymEnv(env)
    except Exception:
        pass

    return env


# ---------------------------------------------------------
# MAKE ENVIRONMENT FROM CSV PATH
# (Wrapper for training pipeline)
# ---------------------------------------------------------
def make_env(csv_path):
    df = pd.read_csv(csv_path)
    return make_env_from_df(
        df,
        window_size=WINDOW_SIZE,
        frame_bound=(WINDOW_SIZE, len(df))
    )


# ---------------------------------------------------------
# TRAIN A SINGLE AGENT
# ---------------------------------------------------------
def train_single_agent(alg, env, timesteps, model_path):
    if alg == "A2C":
        model = A2C("MlpPolicy", env, verbose=0)
    elif alg == "PPO":
        model = PPO("MlpPolicy", env, verbose=0)
    elif alg == "DQN":
        model = DQN("MlpPolicy", env, verbose=0)
    else:
        raise ValueError("Unknown ALG")

    model.learn(total_timesteps=timesteps)
    model.save(model_path)
    return model


# ---------------------------------------------------------
# VALIDATION: RUN THROUGH THE ENV + COMPUTE SHARPE
# ---------------------------------------------------------
def validate_agent(model, val_env):
    obs, info = val_env.reset()
    done = False

    while not done:
        action, _ = model.predict(obs)
        obs, reward, terminated, truncated, info = val_env.step(action)
        done = terminated or truncated

    prof = val_env.get_profit_history()
    sharpe = safe_sharpe(prof)
    return sharpe, prof


# ---------------------------------------------------------
# MAIN TRAINING LOOP
# ---------------------------------------------------------
def main():
    csv_files = [
        "data/RELIANCE.csv",
        "data/TCS.csv",
        "data/INFY.csv",
        "data/HDFCBANK.csv",
        "data/ICICIBANK.csv"
    ]

    TIMESTEPS = 100000

    for path in csv_files:
        stock = os.path.basename(path).replace(".csv", "")
        print(f"\n=== Training {stock} ===")

        env = make_env(path)

        for alg in ["A2C", "PPO", "DQN"]:
            print(f"\nTraining {alg}...")
            model_path = f"models/{stock}_{alg}.zip"

            model = train_single_agent(alg, env, TIMESTEPS, model_path)

            # VALIDATION
            val_env = make_env(path)
            sharpe, prof = validate_agent(model, val_env)
            print(f"{alg} Sharpe: {sharpe:.4f}")


if __name__ == "__main__":
    main()
