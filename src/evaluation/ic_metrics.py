from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def _safe_corr(x: pd.Series, y: pd.Series, method: str = "spearman") -> float:
    """
    Safely compute correlation between two Series after dropping NaNs.
    """
    valid = x.notna() & y.notna()
    if valid.sum() < 3:
        return np.nan
    return x[valid].corr(y[valid], method=method)


def compute_daily_ic(
    df: pd.DataFrame,
    factor_col: str,
    target_col: str,
    method: str = "spearman",
) -> pd.DataFrame:
    """
    Compute daily cross-sectional IC between one factor and one target.

    Returns:
        DataFrame with columns [date, factor, target, ic]
    """
    required_cols = {"date", factor_col, target_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    records = []
    for date, group in df.groupby("date"):
        ic = _safe_corr(group[factor_col], group[target_col], method=method)
        records.append(
            {
                "date": pd.to_datetime(date),
                "factor": factor_col,
                "target": target_col,
                "ic": ic,
            }
        )

    out = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
    return out


def compute_factor_ic_table(
    df: pd.DataFrame,
    factor_cols: Iterable[str],
    target_col: str,
    method: str = "spearman",
) -> pd.DataFrame:
    """
    Compute daily IC time series for multiple factors and stack into one DataFrame.
    """
    factor_cols = list(factor_cols)
    results = []

    for factor_col in factor_cols:
        ic_df = compute_daily_ic(
            df,
            factor_col=factor_col,
            target_col=target_col,
            method=method,
        )
        results.append(ic_df)

    if not results:
        return pd.DataFrame(columns=["date", "factor", "target", "ic"])

    return pd.concat(results, ignore_index=True)


def summarize_ic(ic_df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize IC series by factor.

    Output columns:
    - factor
    - n_obs
    - mean_ic
    - std_ic
    - icir
    - t_stat
    - hit_ratio
    """
    required_cols = {"factor", "ic"}
    missing = required_cols - set(ic_df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    records = []

    for factor, group in ic_df.groupby("factor"):
        ic = group["ic"].dropna()
        n = len(ic)

        if n == 0:
            records.append(
                {
                    "factor": factor,
                    "n_obs": 0,
                    "mean_ic": np.nan,
                    "std_ic": np.nan,
                    "icir": np.nan,
                    "t_stat": np.nan,
                    "hit_ratio": np.nan,
                }
            )
            continue

        mean_ic = ic.mean()
        std_ic = ic.std()
        icir = mean_ic / std_ic if pd.notna(std_ic) and std_ic != 0 else np.nan
        t_stat = mean_ic / (std_ic / np.sqrt(n)) if pd.notna(std_ic) and std_ic != 0 else np.nan
        hit_ratio = (ic > 0).mean()

        records.append(
            {
                "factor": factor,
                "n_obs": n,
                "mean_ic": mean_ic,
                "std_ic": std_ic,
                "icir": icir,
                "t_stat": t_stat,
                "hit_ratio": hit_ratio,
            }
        )

    summary = pd.DataFrame(records)

    # 更稳一点：先看 ICIR，再看 mean_ic
    return summary.sort_values(
        ["icir", "mean_ic"],
        ascending=[False, False],
    ).reset_index(drop=True)


def compute_ic_decay_from_merged(
    merged_df: pd.DataFrame,
    factor_col: str,
    horizons: Iterable[int] = (1, 5, 10, 20),
    method: str = "spearman",
) -> pd.DataFrame:
    """
    Compute IC decay across multiple forward-return horizons for a single factor.

    merged_df must already contain:
    - date
    - ticker
    - factor_col
    - fwd_ret_{h}d for each horizon
    """
    required_base_cols = {"date", "ticker", factor_col}
    missing_base = required_base_cols - set(merged_df.columns)
    if missing_base:
        raise ValueError(f"Missing required columns: {missing_base}")

    horizons = list(horizons)
    records = []

    for h in horizons:
        target_col = f"fwd_ret_{h}d"
        if target_col not in merged_df.columns:
            raise ValueError(f"Missing required target column: {target_col}")

        ic_ts = compute_daily_ic(
            merged_df,
            factor_col=factor_col,
            target_col=target_col,
            method=method,
        )

        records.append(
            {
                "factor": factor_col,
                "horizon": h,
                "mean_ic": ic_ts["ic"].mean(),
                "std_ic": ic_ts["ic"].std(),
                "n_obs": ic_ts["ic"].notna().sum(),
            }
        )

    return pd.DataFrame(records).sort_values("horizon").reset_index(drop=True)


def summarize_ic_decay_for_factors_from_merged(
    merged_df: pd.DataFrame,
    factor_cols: Iterable[str],
    horizons: Iterable[int] = (1, 5, 10, 20),
    method: str = "spearman",
) -> pd.DataFrame:
    """
    Compute IC decay summary for multiple factors from a pre-merged dataset.
    """
    factor_cols = list(factor_cols)
    results = []

    for factor_col in factor_cols:
        decay_df = compute_ic_decay_from_merged(
            merged_df=merged_df,
            factor_col=factor_col,
            horizons=horizons,
            method=method,
        )
        results.append(decay_df)

    if not results:
        return pd.DataFrame(columns=["factor", "horizon", "mean_ic", "std_ic", "n_obs"])

    return pd.concat(results, ignore_index=True)


def build_single_factor_report(
    df: pd.DataFrame,
    factor_cols: Iterable[str],
    target_col: str,
    method: str = "spearman",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience function:
    Returns
    1) full daily IC table
    2) summarized IC table
    """
    ic_table = compute_factor_ic_table(
        df=df,
        factor_cols=factor_cols,
        target_col=target_col,
        method=method,
    )
    summary = summarize_ic(ic_table)
    return ic_table, summary