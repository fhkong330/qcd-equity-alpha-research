from __future__ import annotations

import pandas as pd


def add_reversal_factors(price_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute short-term reversal factors.

    Factors:
    - rev_1d: negative of 1-day return
    - rev_5d: negative of 5-day return
    - rev_21d: negative of 21-day return
    """
    df = price_df.copy()
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    g = df.groupby("ticker")["adj_close"]

    ret_1d = g.pct_change(1)
    ret_5d = g.pct_change(5)
    ret_21d = g.pct_change(21)

    df["rev_1d"] = -ret_1d
    df["rev_5d"] = -ret_5d
    df["rev_21d"] = -ret_21d

    return df


def get_reversal_factor_panel(price_df: pd.DataFrame) -> pd.DataFrame:
    """
    Return long-format reversal factor panel.
    """
    df = add_reversal_factors(price_df)
    factor_cols = ["rev_1d", "rev_5d", "rev_21d"]
    return df[["date", "ticker"] + factor_cols].copy()