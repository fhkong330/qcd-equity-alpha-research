from __future__ import annotations

from typing import Iterable, List

import numpy as np
import pandas as pd


def winsorize_series(series: pd.Series, lower_q: float = 0.01, upper_q: float = 0.99) -> pd.Series:
    """
    Winsorize a Series by clipping to quantiles.
    """
    if series.dropna().empty:
        return series

    lower = series.quantile(lower_q)
    upper = series.quantile(upper_q)
    return series.clip(lower=lower, upper=upper)


def zscore_series(series: pd.Series) -> pd.Series:
    """
    Standard z-score normalization.
    """
    std = series.std()
    if pd.isna(std) or std == 0:
        return pd.Series(np.nan, index=series.index)
    return (series - series.mean()) / std


def rank_normalize_series(series: pd.Series) -> pd.Series:
    """
    Cross-sectional percentile rank scaled to [-1, 1].
    """
    valid = series.notna()
    if valid.sum() == 0:
        return pd.Series(np.nan, index=series.index)

    ranks = series.rank(method="average", pct=True)
    return 2.0 * (ranks - 0.5)


def cross_sectional_winsorize(
    df: pd.DataFrame,
    factor_cols: Iterable[str],
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> pd.DataFrame:
    """
    Winsorize factor columns cross-sectionally by date.
    """
    out = df.copy()
    factor_cols = list(factor_cols)

    for col in factor_cols:
        out[col] = out.groupby("date")[col].transform(
            lambda x: winsorize_series(x, lower_q=lower_q, upper_q=upper_q)
        )

    return out


def cross_sectional_zscore(df: pd.DataFrame, factor_cols: Iterable[str]) -> pd.DataFrame:
    """
    Z-score factor columns cross-sectionally by date.
    """
    out = df.copy()
    factor_cols = list(factor_cols)

    for col in factor_cols:
        out[col] = out.groupby("date")[col].transform(zscore_series)

    return out


def cross_sectional_rank_normalize(df: pd.DataFrame, factor_cols: Iterable[str]) -> pd.DataFrame:
    """
    Rank-normalize factor columns cross-sectionally by date.
    """
    out = df.copy()
    factor_cols = list(factor_cols)

    for col in factor_cols:
        out[col] = out.groupby("date")[col].transform(rank_normalize_series)

    return out


def normalize_factor_panel(
    factor_df: pd.DataFrame,
    factor_cols: Iterable[str],
    method: str = "winsor_zscore",
) -> pd.DataFrame:
    """
    Normalize factor panel using one of:
    - "zscore"
    - "rank"
    - "winsor_zscore"
    - "winsor_rank"
    """
    factor_cols = list(factor_cols)
    out = factor_df.copy()

    if method == "zscore":
        return cross_sectional_zscore(out, factor_cols)

    if method == "rank":
        return cross_sectional_rank_normalize(out, factor_cols)

    if method == "winsor_zscore":
        out = cross_sectional_winsorize(out, factor_cols)
        out = cross_sectional_zscore(out, factor_cols)
        return out

    if method == "winsor_rank":
        out = cross_sectional_winsorize(out, factor_cols)
        out = cross_sectional_rank_normalize(out, factor_cols)
        return out

    raise ValueError(f"Unsupported normalization method: {method}")


def get_factor_columns(df: pd.DataFrame) -> List[str]:
    """
    Infer factor columns as everything except date and ticker.
    """
    excluded = {"date", "ticker"}
    return [col for col in df.columns if col not in excluded]