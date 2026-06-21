from __future__ import annotations

import numpy as np
import pandas as pd

from src.portfolio.signal_builder import assign_quantile_groups


def compute_group_membership_turnover(
    grouped_df: pd.DataFrame,
    ticker_col: str = "ticker",
    date_col: str = "date",
    group_col: str = "group",
) -> pd.DataFrame:
    """
    Compute one-period turnover for each group.

    Turnover definition:
        1 - overlap_ratio(previous_members, current_members)

    overlap_ratio = |intersection| / |previous_group_members|
    """
    required_cols = {ticker_col, date_col, group_col}
    missing = required_cols - set(grouped_df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = grouped_df.copy()
    df = df.dropna(subset=[group_col]).copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values([date_col, group_col, ticker_col]).reset_index(drop=True)

    dates = sorted(df[date_col].unique())
    groups = sorted(df[group_col].dropna().unique())

    records = []
    prev_members = {}

    for date in dates:
        date_slice = df[df[date_col] == date]

        for group in groups:
            members = set(date_slice.loc[date_slice[group_col] == group, ticker_col])

            if group not in prev_members:
                turnover = np.nan
            else:
                prev = prev_members[group]
                if len(prev) == 0:
                    turnover = np.nan
                else:
                    overlap = len(prev & members) / len(prev)
                    turnover = 1.0 - overlap

            records.append(
                {
                    "date": pd.to_datetime(date),
                    "group": group,
                    "turnover": turnover,
                    "n_members": len(members),
                }
            )

            prev_members[group] = members

    out = pd.DataFrame(records).sort_values(["date", "group"]).reset_index(drop=True)
    return out


def summarize_turnover(turnover_df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize turnover by group.
    """
    required_cols = {"group", "turnover"}
    missing = required_cols - set(turnover_df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    summary = (
        turnover_df.groupby("group", as_index=False)["turnover"]
        .agg(["count", "mean", "std", "min", "max"])
        .reset_index()
        .rename(
            columns={
                "count": "n_obs",
                "mean": "avg_turnover",
                "std": "std_turnover",
                "min": "min_turnover",
                "max": "max_turnover",
            }
        )
    )
    return summary.sort_values("group").reset_index(drop=True)


def compute_top_bottom_turnover(
    grouped_df: pd.DataFrame,
    top_group: int,
    bottom_group: int,
    ticker_col: str = "ticker",
    date_col: str = "date",
    group_col: str = "group",
) -> pd.DataFrame:
    """
    Convenience function to extract turnover only for top and bottom groups.
    """
    turnover_df = compute_group_membership_turnover(
        grouped_df=grouped_df,
        ticker_col=ticker_col,
        date_col=date_col,
        group_col=group_col,
    )

    out = turnover_df[turnover_df["group"].isin([top_group, bottom_group])].copy()
    out["bucket"] = out["group"].map(
        {
            top_group: "top_group",
            bottom_group: "bottom_group",
        }
    )
    return out.sort_values(["date", "group"]).reset_index(drop=True)


def build_turnover_report(
    df: pd.DataFrame,
    score_col: str,
    n_groups: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Full turnover workflow:
    1. assign groups
    2. compute turnover
    3. summarize turnover

    Returns:
    - grouped_df
    - turnover_df
    - turnover_summary
    """
    grouped_df = assign_quantile_groups(df, score_col=score_col, n_groups=n_groups)
    turnover_df = compute_group_membership_turnover(grouped_df)
    summary_df = summarize_turnover(turnover_df)
    return grouped_df, turnover_df, summary_df