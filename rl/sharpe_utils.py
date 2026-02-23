import numpy as np

def compute_returns(profit_history):
    profit_history = np.array(profit_history, dtype=float)
    if len(profit_history) < 2:
        return np.array([])
    return (profit_history[1:] - profit_history[:-1]) / (profit_history[:-1] + 1e-8)

def safe_sharpe(profit_history):
    returns = compute_returns(profit_history)
    if len(returns) < 5:
        return 0.0
    mean = returns.mean()
    std = returns.std()
    if std < 1e-8:
        return 0.0
    return (mean / std) * np.sqrt(252)
