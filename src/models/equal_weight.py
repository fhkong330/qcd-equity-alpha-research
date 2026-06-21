from __future__ import annotations

from typing import Iterable

import pandas as pd


def build_equal_weight_score(
    df: pd.DataFrame,
    factor_cols: Iterable[str],
    score_col: str = "ew_score",
) -> pd.DataFrame:
    """
    Build equal-weight composite score as the row-wise mean of factor columns.
    """
    factor_cols = list(factor_cols)
    missing = set(factor_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing factor columns: {missing}")

    out = df.copy()
    out[score_col] = out[factor_cols].mean(axis=1)
    return out


def get_equal_weights(factor_cols: Iterable[str]) -> pd.DataFrame:
    """
    Return a simple equal-weight table.
    """
    factor_cols = list(factor_cols)
    if not factor_cols:
        raise ValueError("factor_cols is empty.")

    w = 1.0 / len(factor_cols)
    return pd.DataFrame(
        {
            "factor": factor_cols,
            "weight": [w] * len(factor_cols),
        }
    )