from __future__ import annotations

import pandas as pd


def compute_daily_returns(price_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add 1-day return column based on adjusted close.
    """
    df = price_df.copy()
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    df["ret_1d"] = df.groupby("ticker")["adj_close"].pct_change()
    return df


def add_momentum_factors(price_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute momentum-style factors.

    Factors:
    - mom_12m_1m: past 252-day return excluding most recent 21 days
    - mom_6m_1m: past 126-day return excluding most recent 21 days
    - mom_3m_1m: past 63-day return excluding most recent 21 days
    """
    df = price_df.copy()
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    g = df.groupby("ticker")["adj_close"]

    df["mom_12m_1m"] = g.shift(21) / g.shift(252) - 1.0
    df["mom_6m_1m"] = g.shift(21) / g.shift(126) - 1.0
    df["mom_3m_1m"] = g.shift(21) / g.shift(63) - 1.0

    return df


def get_momentum_factor_panel(price_df: pd.DataFrame) -> pd.DataFrame:
    """
    Return long-format momentum factor panel.
    """
    df = add_momentum_factors(price_df)
    factor_cols = ["mom_12m_1m", "mom_6m_1m", "mom_3m_1m"]
    return df[["date", "ticker"] + factor_cols].copy()