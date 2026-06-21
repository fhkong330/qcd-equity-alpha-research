from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def build_rank_signal(
    df: pd.DataFrame,
    score_col: str,
    signal_col: str = "rank_signal",
) -> pd.DataFrame:
    """
    Convert raw score into cross-sectional percentile rank by date.
    Range is [0, 1].
    """
    required_cols = {"date", "ticker", score_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()
    out[signal_col] = out.groupby("date")[score_col].rank(method="average", pct=True)
    return out


def build_standardized_signal(
    df: pd.DataFrame,
    score_col: str,
    signal_col: str = "z_signal",
) -> pd.DataFrame:
    """
    Convert score into cross-sectional z-score by date.
    """
    required_cols = {"date", "ticker", score_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()

    def _zscore(x: pd.Series) -> pd.Series:
        std = x.std()
        if pd.isna(std) or std == 0:
            return pd.Series(np.nan, index=x.index)
        return (x - x.mean()) / std

    out[signal_col] = out.groupby("date")[score_col].transform(_zscore)
    return out


def assign_quantile_groups(
    df: pd.DataFrame,
    score_col: str,
    n_groups: int = 10,
    group_col: str = "group",
) -> pd.DataFrame:
    """
    Assign cross-sectional quantile groups by date.
    Highest score -> highest group number.
    """
    required_cols = {"date", "ticker", score_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()

    def _assign(group: pd.DataFrame) -> pd.DataFrame:
        result = pd.Series(np.nan, index=group.index, dtype=float)
        valid = group[score_col].notna()

        if valid.sum() < n_groups:
            group[group_col] = result
            return group

        ranks = group.loc[valid, score_col].rank(method="first")
        bins = pd.qcut(ranks, q=n_groups, labels=False) + 1
        result.loc[valid] = bins.astype(float)
        group[group_col] = result
        return group

    out = out.groupby("date", group_keys=False).apply(_assign)
    return out


def build_long_short_flag(
    df: pd.DataFrame,
    group_col: str = "group",
    top_group: int = 10,
    bottom_group: int = 1,
    position_col: str = "position",
) -> pd.DataFrame:
    """
    Build simple long/short flag:
    top group -> +1
    bottom group -> -1
    others -> 0
    """
    required_cols = {"date", "ticker", group_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()
    out[position_col] = 0
    out.loc[out[group_col] == top_group, position_col] = 1
    out.loc[out[group_col] == bottom_group, position_col] = -1
    return out


def build_portfolio_signal_panel(
    df: pd.DataFrame,
    score_col: str,
    n_groups: int = 10,
    top_group: int = 10,
    bottom_group: int = 1,
) -> pd.DataFrame:
    """
    End-to-end signal panel:
    - rank signal
    - z-score signal
    - quantile groups
    - long/short position flag
    """
    out = build_rank_signal(df, score_col=score_col, signal_col="rank_signal")
    out = build_standardized_signal(out, score_col=score_col, signal_col="z_signal")
    out = assign_quantile_groups(out, score_col=score_col, n_groups=n_groups, group_col="group")
    out = build_long_short_flag(
        out,
        group_col="group",
        top_group=top_group,
        bottom_group=bottom_group,
        position_col="position",
    )
    return out