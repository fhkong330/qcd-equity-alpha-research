from __future__ import annotations

import numpy as np
import pandas as pd


def add_volatility_factors(price_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute volatility-related factors.

    Factors:
    - vol_20d: rolling std of daily returns over 20 days
    - vol_60d: rolling std of daily returns over 60 days
    - atr_14: average true range over 14 days, scaled by adjusted close
    """
    df = price_df.copy()
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    df["ret_1d"] = df.groupby("ticker")["adj_close"].pct_change()

    df["vol_20d"] = (
        df.groupby("ticker")["ret_1d"]
        .rolling(window=20, min_periods=15)
        .std()
        .reset_index(level=0, drop=True)
    )

    df["vol_60d"] = (
        df.groupby("ticker")["ret_1d"]
        .rolling(window=60, min_periods=40)
        .std()
        .reset_index(level=0, drop=True)
    )

    prev_close = df.groupby("ticker")["close"].shift(1)

    high_low = df["high"] - df["low"]
    high_prev_close = (df["high"] - prev_close).abs()
    low_prev_close = (df["low"] - prev_close).abs()

    true_range = np.maximum(high_low, np.maximum(high_prev_close, low_prev_close))
    df["true_range"] = true_range

    df["atr_14"] = (
        df.groupby("ticker")["true_range"]
        .rolling(window=14, min_periods=10)
        .mean()
        .reset_index(level=0, drop=True)
    )

    df["atr_14"] = df["atr_14"] / df["adj_close"]

    return df


def get_volatility_factor_panel(price_df: pd.DataFrame) -> pd.DataFrame:
    """
    Return long-format volatility factor panel.
    """
    df = add_volatility_factors(price_df)
    factor_cols = ["vol_20d", "vol_60d", "atr_14"]
    return df[["date", "ticker"] + factor_cols].copy()