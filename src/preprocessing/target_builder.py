from __future__ import annotations

from typing import Iterable

import pandas as pd


def add_forward_returns(
    price_df: pd.DataFrame,
    horizons: Iterable[int] = (5, 10, 20),
    price_col: str = "adj_close",
) -> pd.DataFrame:
    """
    Add forward returns for multiple horizons.

    Example:
    fwd_ret_5d = adj_close(t+5) / adj_close(t) - 1
    """
    df = price_df.copy()
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    g = df.groupby("ticker")[price_col]
    current_price = df[price_col]

    for h in horizons:
        future_price = g.shift(-h)
        df[f"fwd_ret_{h}d"] = future_price / current_price - 1.0

    return df


def add_excess_forward_returns(
    stock_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    horizons: Iterable[int] = (5, 10, 20),
    stock_price_col: str = "adj_close",
    benchmark_price_col: str = "adj_close",
) -> pd.DataFrame:
    """
    Add benchmark-relative forward returns.

    Output columns:
    excess_fwd_ret_{h}d = stock_fwd_ret_{h}d - benchmark_fwd_ret_{h}d
    """
    stock = stock_df.copy()
    benchmark = benchmark_df.copy()

    stock = add_forward_returns(stock, horizons=horizons, price_col=stock_price_col)
    benchmark = add_forward_returns(benchmark, horizons=horizons, price_col=benchmark_price_col)

    benchmark_cols = ["date"] + [f"fwd_ret_{h}d" for h in horizons]
    benchmark = benchmark[benchmark_cols].drop_duplicates("date").copy()

    benchmark = benchmark.rename(
        columns={f"fwd_ret_{h}d": f"bench_fwd_ret_{h}d" for h in horizons}
    )

    merged = stock.merge(benchmark, on="date", how="left")

    for h in horizons:
        merged[f"excess_fwd_ret_{h}d"] = (
            merged[f"fwd_ret_{h}d"] - merged[f"bench_fwd_ret_{h}d"]
        )

    return merged


def build_model_dataset(
    factor_df: pd.DataFrame,
    target_df: pd.DataFrame,
    target_col: str = "fwd_ret_5d",
) -> pd.DataFrame:
    """
    Merge normalized factor panel with target column.
    """
    required_factor_cols = {"date", "ticker"}
    required_target_cols = {"date", "ticker", target_col}

    if not required_factor_cols.issubset(factor_df.columns):
        raise ValueError("factor_df must contain 'date' and 'ticker'.")
    if not required_target_cols.issubset(target_df.columns):
        raise ValueError(f"target_df must contain 'date', 'ticker', and '{target_col}'.")

    merged = factor_df.merge(
        target_df[["date", "ticker", target_col]],
        on=["date", "ticker"],
        how="inner",
    )

    merged = merged.sort_values(["date", "ticker"]).reset_index(drop=True)
    return merged