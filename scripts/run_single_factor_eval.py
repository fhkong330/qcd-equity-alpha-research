from __future__ import annotations

import pandas as pd

from src.evaluation.ic_metrics import (
    build_single_factor_report,
    summarize_ic_decay_for_factors_from_merged,
)
from src.evaluation.serial_corr import build_serial_corr_report
from src.evaluation.turnover import build_turnover_report
from src.preprocessing.normalize import get_factor_columns
from src.preprocessing.target_builder import add_forward_returns, build_model_dataset
from src.utils.paths import INTERIM_DATA_DIR, PROCESSED_DATA_DIR, TABLES_DIR, ensure_directories


def select_top_factors(
    ic_summary: pd.DataFrame,
    top_n: int = 5,
    min_obs: int = 100,
) -> list[str]:
    """
    Select top factors using a more stable rule:
    - enough observations
    - positive mean IC
    - rank by ICIR, then mean IC
    """
    filtered = ic_summary.copy()
    filtered = filtered[filtered["n_obs"] >= min_obs]
    filtered = filtered[filtered["mean_ic"] > 0]

    if filtered.empty:
        # fallback: if no factor passes, use original ranking
        return ic_summary["factor"].head(top_n).tolist()

    filtered = filtered.sort_values(
        ["icir", "mean_ic", "t_stat"],
        ascending=[False, False, False],
    )

    return filtered["factor"].head(top_n).tolist()


def main() -> None:
    ensure_directories()

    print("Loading normalized factors and targets...")
    factor_df = pd.read_parquet(
        PROCESSED_DATA_DIR / "normalized_factors" / "normalized_factor_panel.parquet"
    )
    target_df = pd.read_parquet(
        PROCESSED_DATA_DIR / "targets" / "forward_returns.parquet"
    )
    cleaned_prices = pd.read_parquet(
        INTERIM_DATA_DIR / "cleaned_prices_for_research.parquet"
    )

    factor_cols = get_factor_columns(factor_df)

    print("Building factor + target dataset for 5D forward return...")
    model_df = build_model_dataset(
        factor_df=factor_df,
        target_df=target_df,
        target_col="fwd_ret_5d",
    )

    print("Computing IC table and IC summary...")
    ic_table, ic_summary = build_single_factor_report(
        df=model_df,
        factor_cols=factor_cols,
        target_col="fwd_ret_5d",
        method="spearman",
    )

    ic_table.to_parquet(TABLES_DIR / "single_factor_ic_table.parquet", index=False)
    ic_summary.to_csv(TABLES_DIR / "single_factor_ic_summary.csv", index=False)

    print("Preparing forward returns for IC decay...")
    price_with_fwd = add_forward_returns(
        cleaned_prices[["date", "ticker", "adj_close"]].copy(),
        horizons=(1, 5, 10, 20),
        price_col="adj_close",
    )

    factor_with_fwd = factor_df.merge(
        price_with_fwd[
            ["date", "ticker", "fwd_ret_1d", "fwd_ret_5d", "fwd_ret_10d", "fwd_ret_20d"]
        ],
        on=["date", "ticker"],
        how="inner",
    )

    print("Computing IC decay...")
    ic_decay = summarize_ic_decay_for_factors_from_merged(
        merged_df=factor_with_fwd,
        factor_cols=factor_cols,
        horizons=(1, 5, 10, 20),
        method="spearman",
    )
    ic_decay.to_csv(TABLES_DIR / "single_factor_ic_decay.csv", index=False)

    print("Selecting top factors...")
    top_factors = select_top_factors(
        ic_summary=ic_summary,
        top_n=5,
        min_obs=100,
    )

    print("Computing turnover and serial correlation for top factors...")
    turnover_summaries = []
    rank_autocorr_summaries = []
    value_autocorr_summaries = []

    for factor in top_factors:
        print(f"Evaluating turnover/stability for factor: {factor}")

        tmp = model_df[["date", "ticker", factor]].copy()
        tmp = tmp.rename(columns={factor: "score"})

        grouped_df, turnover_df, turnover_summary = build_turnover_report(
            df=tmp,
            score_col="score",
            n_groups=10,
        )
        turnover_summary["factor"] = factor
        turnover_summaries.append(turnover_summary)

        rank_ts, rank_summary, value_by_ticker, value_summary = build_serial_corr_report(
            df=tmp,
            score_col="score",
            lags=(1, 5, 10, 20),
        )
        rank_summary["factor"] = factor
        value_summary["factor"] = factor
        rank_autocorr_summaries.append(rank_summary)
        value_autocorr_summaries.append(value_summary)

    if turnover_summaries:
        turnover_summary_all = pd.concat(turnover_summaries, ignore_index=True)
        turnover_summary_all.to_csv(
            TABLES_DIR / "top_factor_turnover_summary.csv",
            index=False,
        )

    if rank_autocorr_summaries:
        rank_autocorr_summary_all = pd.concat(rank_autocorr_summaries, ignore_index=True)
        rank_autocorr_summary_all.to_csv(
            TABLES_DIR / "top_factor_rank_autocorr_summary.csv",
            index=False,
        )

    if value_autocorr_summaries:
        value_autocorr_summary_all = pd.concat(value_autocorr_summaries, ignore_index=True)
        value_autocorr_summary_all.to_csv(
            TABLES_DIR / "top_factor_value_autocorr_summary.csv",
            index=False,
        )

    print("Single-factor evaluation completed.")
    print(f"Top factors selected: {top_factors}")


if __name__ == "__main__":
    main()