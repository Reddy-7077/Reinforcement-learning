# data_prep_2y.py
"""
Download 2 years of NSE stock data, fix yfinance 2D columns,
compute RSI(14), MVA-50, MVA-200 and save CSVs to ./data.
This yields enough rows for windowing + MVA-200 + train/val/test splits.
"""

import os
import datetime
import yfinance as yf
import pandas as pd
import numpy as np
import ta

TICKERS = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS"]
OUT_DIR = "data"
os.makedirs(OUT_DIR, exist_ok=True)

def flatten_columns(df):
    # Only fix OHLCV columns that exist; some yfinance versions omit 'Adj Close'
    # If columns are a MultiIndex (from single-ticker download), flatten them
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)  # drop the ticker level
    
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: x[0] if isinstance(x, (list, tuple, np.ndarray)) else x)
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def download_and_process(ticker):
    today = datetime.datetime.today()
    start = today - datetime.timedelta(days=365 * 2)  # 2 years

    print(f"\n📥 Downloading {ticker} from {start.date()} to {today.date()} ...")
    df = yf.download(ticker, start=start.strftime("%Y-%m-%d"), end=today.strftime("%Y-%m-%d"), progress=False)

    if df is None or df.empty:
        print(f"❌ No data for {ticker}")
        return

    df = df.reset_index()
    df = flatten_columns(df)

    # Drop rows with missing close prices
    df = df[df["Close"].notna()].reset_index(drop=True)

    # Indicators
    df["RSI_14"] = ta.momentum.rsi(pd.Series(df["Close"].values, index=df.index), window=14, fillna=True)
    df["MVA_50"] = df["Close"].rolling(window=50, min_periods=1).mean()
    df["MVA_200"] = df["Close"].rolling(window=200, min_periods=1).mean()

    # Now drop initial rows until MVA_200 is defined to ensure MVA_200 exists
    df = df.dropna(subset=["MVA_200"]).reset_index(drop=True)

    if len(df) < 250:
        print(f"⚠️ Warning: after MVA_200 drop, {ticker} has only {len(df)} rows — consider increasing history.")
    df["Ticker"] = ticker.replace(".NS", "")

    out_path = os.path.join(OUT_DIR, f"{ticker.replace('.NS','')}.csv")
    df.to_csv(out_path, index=False)
    print(f"✔ Saved {out_path} | Rows: {len(df)}")

if __name__ == "__main__":
    for t in TICKERS:
        try:
            download_and_process(t)
        except Exception as e:
            print("Error:", t, e)

    print("\n🎉 All done. CSVs are in ./data/")
