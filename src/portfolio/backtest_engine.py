from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def compute_group_forward_returns(
    signal_df: pd.DataFrame,
    target_col: str,
    group_col: str = "group",
) -> pd.DataFrame:
    """
    Compute mean forward return for each date x group.
    """
    required_cols = {"date", "ticker", group_col, target_col}
    missing = required_cols - set(signal_df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = signal_df.dropna(subset=[group_col, target_col]).copy()
    df["date"] = pd.to_datetime(df["date"])

    out = (
        df.groupby(["date", group_col], as_index=False)[target_col]
        .mean()
        .rename(columns={target_col: "group_return"})
        .sort_values(["date", group_col])
        .reset_index(drop=True)
    )
    return out


def compute_long_short_returns(
    signal_df: pd.DataFrame,
    target_col: str,
    group_col: str = "group",
    top_group: int = 10,
    bottom_group: int = 1,
) -> pd.DataFrame:
    """
    Compute long-short return = top group mean return - bottom group mean return.
    """
    group_ret = compute_group_forward_returns(
        signal_df=signal_df,
        target_col=target_col,
        group_col=group_col,
    )

    pivot = group_ret.pivot(index="date", columns=group_col, values="group_return")
    pivot = pivot.sort_index()

    if top_group not in pivot.columns or bottom_group not in pivot.columns:
        out = pd.DataFrame(
            {
                "date": pivot.index,
                "top_return": np.nan,
                "bottom_return": np.nan,
                "long_short_return": np.nan,
            }
        ).reset_index(drop=True)
        return out

    out = pd.DataFrame(
        {
            "date": pivot.index,
            "top_return": pivot[top_group],
            "bottom_return": pivot[bottom_group],
        }
    ).reset_index(drop=True)

    out["long_short_return"] = out["top_return"] - out["bottom_return"]
    return out.sort_values("date").reset_index(drop=True)


def compute_top_group_returns(
    signal_df: pd.DataFrame,
    target_col: str,
    group_col: str = "group",
    top_group: int = 10,
) -> pd.DataFrame:
    """
    Compute return series for the top group only.
    """
    group_ret = compute_group_forward_returns(
        signal_df=signal_df,
        target_col=target_col,
        group_col=group_col,
    )
    out = group_ret[group_ret[group_col] == top_group].copy()
    out = out.rename(columns={"group_return": "top_group_return"})
    return out[["date", "top_group_return"]].sort_values("date").reset_index(drop=True)


def compute_bottom_group_returns(
    signal_df: pd.DataFrame,
    target_col: str,
    group_col: str = "group",
    bottom_group: int = 1,
) -> pd.DataFrame:
    """
    Compute return series for the bottom group only.
    """
    group_ret = compute_group_forward_returns(
        signal_df=signal_df,
        target_col=target_col,
        group_col=group_col,
    )
    out = group_ret[group_ret[group_col] == bottom_group].copy()
    out = out.rename(columns={"group_return": "bottom_group_return"})
    return out[["date", "bottom_group_return"]].sort_values("date").reset_index(drop=True)


def add_cumulative_return(
    returns_df: pd.DataFrame,
    return_col: str,
    cumulative_col: str = "cumulative_return",
) -> pd.DataFrame:
    """
    Add cumulative return series:
    cum = (1+r).cumprod() - 1
    """
    required_cols = {"date", return_col}
    missing = required_cols - set(returns_df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = returns_df.copy()
    out = out.sort_values("date").reset_index(drop=True)
    out[cumulative_col] = (1.0 + out[return_col].fillna(0.0)).cumprod() - 1.0
    return out


def build_group_backtest_panel(
    signal_df: pd.DataFrame,
    target_col: str,
    group_col: str = "group",
    top_group: int = 10,
    bottom_group: int = 1,
) -> dict:
    """
    Full group backtest output.

    Returns:
    - group_returns
    - long_short_returns
    - top_group_returns
    - bottom_group_returns
    """
    group_returns = compute_group_forward_returns(
        signal_df=signal_df,
        target_col=target_col,
        group_col=group_col,
    )

    long_short_returns = compute_long_short_returns(
        signal_df=signal_df,
        target_col=target_col,
        group_col=group_col,
        top_group=top_group,
        bottom_group=bottom_group,
    )
    long_short_returns = add_cumulative_return(
        long_short_returns,
        return_col="long_short_return",
        cumulative_col="long_short_cumulative_return",
    )

    top_group_returns = compute_top_group_returns(
        signal_df=signal_df,
        target_col=target_col,
        group_col=group_col,
        top_group=top_group,
    )
    top_group_returns = add_cumulative_return(
        top_group_returns,
        return_col="top_group_return",
        cumulative_col="top_group_cumulative_return",
    )

    bottom_group_returns = compute_bottom_group_returns(
        signal_df=signal_df,
        target_col=target_col,
        group_col=group_col,
        bottom_group=bottom_group,
    )
    bottom_group_returns = add_cumulative_return(
        bottom_group_returns,
        return_col="bottom_group_return",
        cumulative_col="bottom_group_cumulative_return",
    )

    return {
        "group_returns": group_returns,
        "long_short_returns": long_short_returns,
        "top_group_returns": top_group_returns,
        "bottom_group_returns": bottom_group_returns,
    }


def compute_group_spread_table(
    signal_df: pd.DataFrame,
    target_col: str,
    group_col: str = "group",
) -> pd.DataFrame:
    """
    Compute average return by group across the whole sample.
    """
    group_ret = compute_group_forward_returns(
        signal_df=signal_df,
        target_col=target_col,
        group_col=group_col,
    )

    out = (
        group_ret.groupby(group_col, as_index=False)["group_return"]
        .agg(["count", "mean", "std", "min", "max"])
        .reset_index()
        .rename(
            columns={
                "count": "n_obs",
                "mean": "avg_group_return",
                "std": "std_group_return",
                "min": "min_group_return",
                "max": "max_group_return",
            }
        )
        .sort_values(group_col)
        .reset_index(drop=True)
    )
    return out