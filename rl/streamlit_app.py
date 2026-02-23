import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from stable_baselines3 import A2C, PPO, DQN

# Use the env builder from train_agents
from train_agents import make_env

# Local constants to match ImprovedStocksEnv
WINDOW_SIZE = 10
FEATURE_COLUMNS = ["Close", "log_return", "volatility", "momentum", "range"]
SEED = 42

st.set_page_config(page_title="RL Trading Dashboard", layout="wide")
st.title("RL Trading — Equity + Trade Markers")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# --- load CSVs
csv_files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.csv')])
if not csv_files:
    st.warning("No CSV files in ./data — run data_prep.py first.")
    st.stop()

col1, col2 = st.columns([2.5, 1.5])

with col1:
    ticker_choice = st.selectbox("Select CSV", csv_files)
    df_path = os.path.join(DATA_DIR, ticker_choice)
    df = pd.read_csv(df_path)

    st.subheader(f"Last rows — {ticker_choice}")
    st.dataframe(df.tail(10))

    # Price + MAs
    fig_price, ax_price = plt.subplots(figsize=(11, 4))
    ax_price.plot(pd.to_datetime(df['Date']), df['Close'], label='Close')
    if 'MVA_50' in df.columns:
        ax_price.plot(pd.to_datetime(df['Date']), df['MVA_50'], label='MVA50')
    if 'MVA_200' in df.columns:
        ax_price.plot(pd.to_datetime(df['Date']), df['MVA_200'], label='MVA200')
    ax_price.set_title('Price & Moving Averages')
    ax_price.legend()
    plt.xticks(rotation=45)
    st.pyplot(fig_price)

    # RSI
    if 'RSI_14' in df.columns:
        fig_rsi, ax_rsi = plt.subplots(figsize=(11,3))
        ax_rsi.plot(pd.to_datetime(df['Date']), df['RSI_14'], label='RSI')
        ax_rsi.axhline(70, color='red', linestyle='--', alpha=0.4)
        ax_rsi.axhline(30, color='green', linestyle='--', alpha=0.4)
        ax_rsi.set_title('RSI (14)')
        plt.xticks(rotation=45)
        st.pyplot(fig_rsi)

with col2:
    st.subheader('Available models')
    model_files = sorted([f for f in os.listdir(MODELS_DIR) if f.endswith('.zip')])
    if model_files:
        st.write(model_files)
    else:
        st.info('No models in ./models — run train_agents.py')

# --- Run model replay and plot equity + markers
st.markdown('---')
st.header('Run a saved model (deterministic replay)')

model_choice = st.selectbox('Choose model', ['None'] + [os.path.splitext(m)[0] for m in model_files])

if model_choice != 'None':
    model_path = os.path.join(MODELS_DIR, model_choice + '.zip')
    # select class
    if model_choice.endswith('_A2C'):
        Agent = A2C
    elif model_choice.endswith('_PPO'):
        Agent = PPO
    elif model_choice.endswith('_DQN'):
        Agent = DQN
    else:
        st.error('Model name must end with _A2C/_PPO/_DQN')
        st.stop()

    agent = Agent.load(model_path)

    st.info('Building environment...')
    env = make_env(df_path)

    # helper to get underlying env (try to unwrap wrappers)
    def _get_base(e):
        base = e
        try:
            # if wrapped by adapter, .unwrapped may exist
            base = getattr(base, 'unwrapped', base)
            base = getattr(base, 'unwrapped', base)
        except Exception:
            pass
        return base

    base = _get_base(env)

    # reset
    res = env.reset(seed=SEED)
    if isinstance(res, tuple):
        obs, info = res
    else:
        obs, info = res, {}

    st.info('Running deterministic replay...')

    positions_history = []
    df_idxs = []

    # initial
    init_pos = info.get('position') if isinstance(info, dict) else None
    if init_pos is None:
        init_pos = getattr(base, 'position', None)
    positions_history.append(init_pos)

    # compute start mapping if possible
    start_offset = None
    try:
        start_offset = base.frame_bound[0] - base.window_size
    except Exception:
        start_offset = None

    total_reward = 0.0
    done = False
    step_i = 0
    while not done:
        obs = np.array(obs, dtype=float)
        action, _ = agent.predict(obs, deterministic=True)
        step_out = env.step(action)
        if len(step_out) == 5:
            obs, reward, terminated, truncated, info = step_out
        else:
            obs, reward, done, info = step_out
            terminated, truncated = done, False

        total_reward += float(reward)

        # record position
        cur_pos = info.get('position') if isinstance(info, dict) else None
        if cur_pos is None:
            cur_pos = getattr(base, 'position', None)
        positions_history.append(cur_pos)

        # try to map tick -> df index and record price idx
        idx = None
        try:
            current_tick = getattr(base, '_current_tick', None)
            if current_tick is not None and start_offset is not None:
                idx = int(start_offset + int(current_tick))
                df_idxs.append(idx)
            else:
                df_idxs.append(None)
        except Exception:
            df_idxs.append(None)

        step_i += 1
        if terminated or truncated:
            break

    st.success(f'Replay complete — Total Reward: {total_reward:.6f}')

    # plot equity curve
    try:
        prof = env.get_profit_history()
        x = list(range(len(prof)))
        fig, ax = plt.subplots(figsize=(12,4))
        ax.plot(x, prof, label='Equity (Total Profit)', color='tab:blue')

        # detect trades where position changed
        trade_idxs = []
        trade_types = []
        for i in range(1, len(positions_history)):
            if positions_history[i] != positions_history[i-1]:
                trade_idxs.append(i)
                s = str(positions_history[i])
                if 'Long' in s:
                    trade_types.append('buy')
                elif 'Short' in s:
                    trade_types.append('sell')
                else:
                    trade_types.append('other')

        for ti, tt in zip(trade_idxs, trade_types):
            if ti < len(prof):
                y = prof[ti]
                if tt == 'buy':
                    ax.plot(ti, y, '^', color='green', markersize=10)
                elif tt == 'sell':
                    ax.plot(ti, y, 'v', color='red', markersize=10)
                else:
                    ax.plot(ti, y, 'o', color='gray', markersize=6)

        ax.set_title(f'Equity — final profit {prof[-1]:.4f}')
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Total Profit')
        ax.legend()
        st.pyplot(fig)
    except Exception as e:
        st.warning('Unable to plot equity: ' + str(e))

    # Price chart with trade markers (if we mapped df indices)
    try:
        fig2, ax2 = plt.subplots(figsize=(12,4))
        ax2.plot(pd.to_datetime(df['Date']), df['Close'], label='Close')
        buy_x = []
        buy_y = []
        sell_x = []
        sell_y = []
        for i, idx in enumerate(df_idxs):
            if idx is None:
                continue
            if i < len(positions_history) and i>0 and positions_history[i] != positions_history[i-1]:
                s = str(positions_history[i])
                if 'Long' in s:
                    buy_x.append(pd.to_datetime(df['Date'].iloc[idx]))
                    buy_y.append(df['Close'].iloc[idx])
                elif 'Short' in s:
                    sell_x.append(pd.to_datetime(df['Date'].iloc[idx]))
                    sell_y.append(df['Close'].iloc[idx])

        if buy_x:
            ax2.scatter(buy_x, buy_y, marker='^', color='green', s=80, label='Buy')
        if sell_x:
            ax2.scatter(sell_x, sell_y, marker='v', color='red', s=80, label='Sell')
        ax2.set_title('Price with Trade Markers')
        ax2.legend()
        plt.xticks(rotation=45)
        st.pyplot(fig2)
    except Exception as e:
        st.warning('Unable to plot price trades: ' + str(e))

    # offer download of profit history
    try:
        prof = env.get_profit_history()
        prof_df = pd.DataFrame({'timestep': list(range(len(prof))), 'total_profit': prof})
        st.download_button('Download equity CSV', prof_df.to_csv(index=False).encode('utf-8'), file_name=f'{model_choice}_equity.csv')
    except Exception:
        pass

st.caption('Note: Models trained with low timesteps may produce degenerate policies; retrain with more timesteps for better behavior.')
