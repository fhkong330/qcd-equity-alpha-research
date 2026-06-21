from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def compute_cross_sectional_rank_autocorr(
    df: pd.DataFrame,
    score_col: str,
    lag: int = 1,
) -> pd.DataFrame:
    """
    Compute time-series of cross-sectional rank autocorrelation.

    For each date t, compute correlation between:
    ranks(score at t) and ranks(score at t-lag)
    across tickers.

    Returns:
        date, lag, rank_autocorr
    """
    required_cols = {"date", "ticker", score_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = df[["date", "ticker", score_col]].copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["date", "ticker"]).reset_index(drop=True)

    pivot = data.pivot(index="date", columns="ticker", values=score_col)
    ranked = pivot.rank(axis=1, method="average", pct=True)

    records = []
    for i in range(lag, len(ranked)):
        current_date = ranked.index[i]
        current_row = ranked.iloc[i]
        prev_row = ranked.iloc[i - lag]

        valid = current_row.notna() & prev_row.notna()
        if valid.sum() < 3:
            corr = np.nan
        else:
            corr = current_row[valid].corr(prev_row[valid], method="pearson")

        records.append(
            {
                "date": current_date,
                "lag": lag,
                "rank_autocorr": corr,
            }
        )

    return pd.DataFrame(records)


def summarize_rank_autocorr(rank_autocorr_df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize rank autocorrelation by lag.
    """
    required_cols = {"lag", "rank_autocorr"}
    missing = required_cols - set(rank_autocorr_df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    summary = (
        rank_autocorr_df.groupby("lag", as_index=False)["rank_autocorr"]
        .agg(["count", "mean", "std", "min", "max"])
        .reset_index()
        .rename(
            columns={
                "count": "n_obs",
                "mean": "avg_rank_autocorr",
                "std": "std_rank_autocorr",
                "min": "min_rank_autocorr",
                "max": "max_rank_autocorr",
            }
        )
    )
    return summary.sort_values("lag").reset_index(drop=True)


def compute_multiple_lag_rank_autocorr(
    df: pd.DataFrame,
    score_col: str,
    lags: Iterable[int] = (1, 5, 10, 20),
) -> pd.DataFrame:
    """
    Compute rank autocorrelation for multiple lags.
    """
    results = []
    for lag in lags:
        lag_df = compute_cross_sectional_rank_autocorr(df, score_col=score_col, lag=lag)
        results.append(lag_df)

    if not results:
        return pd.DataFrame(columns=["date", "lag", "rank_autocorr"])

    return pd.concat(results, ignore_index=True)


def compute_factor_value_autocorr(
    df: pd.DataFrame,
    score_col: str,
    lag: int = 1,
) -> pd.DataFrame:
    """
    Compute average per-ticker value autocorrelation for a factor/score.

    For each ticker, corr(score_t, score_t-lag).
    """
    required_cols = {"date", "ticker", score_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = df[["date", "ticker", score_col]].copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["ticker", "date"]).reset_index(drop=True)

    records = []

    for ticker, group in data.groupby("ticker"):
        s = group[score_col]
        shifted = s.shift(lag)

        valid = s.notna() & shifted.notna()
        if valid.sum() < 3:
            corr = np.nan
        else:
            corr = s[valid].corr(shifted[valid], method="pearson")

        records.append(
            {
                "ticker": ticker,
                "lag": lag,
                "value_autocorr": corr,
            }
        )

    return pd.DataFrame(records)


def summarize_factor_value_autocorr(value_autocorr_df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize factor value autocorrelation by lag.
    """
    required_cols = {"lag", "value_autocorr"}
    missing = required_cols - set(value_autocorr_df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    summary = (
        value_autocorr_df.groupby("lag", as_index=False)["value_autocorr"]
        .agg(["count", "mean", "std", "min", "max"])
        .reset_index()
        .rename(
            columns={
                "count": "n_obs",
                "mean": "avg_value_autocorr",
                "std": "std_value_autocorr",
                "min": "min_value_autocorr",
                "max": "max_value_autocorr",
            }
        )
    )
    return summary.sort_values("lag").reset_index(drop=True)


def compute_multiple_lag_value_autocorr(
    df: pd.DataFrame,
    score_col: str,
    lags: Iterable[int] = (1, 5, 10, 20),
) -> pd.DataFrame:
    """
    Compute per-ticker value autocorrelation for multiple lags.
    """
    results = []
    for lag in lags:
        lag_df = compute_factor_value_autocorr(df, score_col=score_col, lag=lag)
        results.append(lag_df)

    if not results:
        return pd.DataFrame(columns=["ticker", "lag", "value_autocorr"])

    return pd.concat(results, ignore_index=True)


def build_serial_corr_report(
    df: pd.DataFrame,
    score_col: str,
    lags: Iterable[int] = (1, 5, 10, 20),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Full serial-correlation workflow.

    Returns:
    - rank_autocorr_ts
    - rank_autocorr_summary
    - value_autocorr_by_ticker
    - value_autocorr_summary
    """
    rank_ts = compute_multiple_lag_rank_autocorr(df, score_col=score_col, lags=lags)
    rank_summary = summarize_rank_autocorr(rank_ts)

    value_by_ticker = compute_multiple_lag_value_autocorr(df, score_col=score_col, lags=lags)
    value_summary = summarize_factor_value_autocorr(value_by_ticker)

    return rank_ts, rank_summary, value_by_ticker, value_summary