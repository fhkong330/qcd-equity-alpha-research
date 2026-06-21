from __future__ import annotations

import pandas as pd

from src.evaluation.ic_metrics import build_single_factor_report
from src.models.rolling_trainer import run_model_suite
from src.portfolio.backtest_engine import build_group_backtest_panel, compute_group_spread_table
from src.portfolio.portfolio_metrics import summarize_backtest_dict
from src.portfolio.signal_builder import build_portfolio_signal_panel
from src.preprocessing.normalize import get_factor_columns
from src.preprocessing.target_builder import build_model_dataset
from src.utils.config import LOOKBACK_WINDOW, REBALANCE_FREQ
from src.utils.paths import BACKTESTS_DIR, DIAGNOSTICS_DIR, PROCESSED_DATA_DIR, TABLES_DIR, ensure_directories


MODEL_SPECS = {
    "ols": {},
    "ridge": {"alpha": 1.0},
    "lasso": {"alpha": 0.001},
    "elasticnet": {"alpha": 0.001, "l1_ratio": 0.5},
    "random_forest": {
        "n_estimators": 200,
        "max_depth": 5,
        "min_samples_leaf": 5,
    },
    "xgboost": {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 4,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    },
}


def main() -> None:
    ensure_directories()

    print("Loading normalized factors and targets...")
    factor_df = pd.read_parquet(
        PROCESSED_DATA_DIR / "normalized_factors" / "normalized_factor_panel.parquet"
    )
    target_df = pd.read_parquet(
        PROCESSED_DATA_DIR / "targets" / "forward_returns.parquet"
    )

    factor_cols = get_factor_columns(factor_df)

    print("Building model dataset...")
    model_df = build_model_dataset(
        factor_df=factor_df,
        target_df=target_df,
        target_col="fwd_ret_20d",
    )

    print("Running full model suite...")
    results = run_model_suite(
        df=model_df,
        factor_cols=factor_cols,
        target_col="fwd_ret_20d",
        model_specs=MODEL_SPECS,
        lookback_window=LOOKBACK_WINDOW,
        rebalance_freq=REBALANCE_FREQ,
        min_train_rows=500,
    )

    summary_frames = []
    spread_frames = []
    metadata_frames = []
    ic_summary_frames = []

    for model_name, result in results.items():
        print(f"Processing outputs for model: {model_name}")

        pred_df = result["predictions"]
        coef_df = result["coefficients"]
        meta_df = result["metadata"]

        if pred_df.empty:
            print(f"Skipping {model_name}: no predictions generated.")
            continue

        pred_path = DIAGNOSTICS_DIR / f"{model_name}_predictions.parquet"
        coef_path = DIAGNOSTICS_DIR / f"{model_name}_coefficients.csv"
        meta_path = DIAGNOSTICS_DIR / f"{model_name}_metadata.csv"

        pred_df.to_parquet(pred_path, index=False)
        coef_df.to_csv(coef_path, index=False)
        meta_df.to_csv(meta_path, index=False)

        metadata_frames.append(meta_df.assign(model_name=model_name))

        pred_col = f"{model_name}_pred"

        signal_df = build_portfolio_signal_panel(
            df=pred_df[["date", "ticker", pred_col, "fwd_ret_20d"]].copy(),
            score_col=pred_col,
            n_groups=10,
            top_group=10,
            bottom_group=1,
        )

        signal_path = BACKTESTS_DIR / f"{model_name}_signal_panel.parquet"
        signal_df.to_parquet(signal_path, index=False)

        backtest = build_group_backtest_panel(
            signal_df=signal_df,
            target_col="fwd_ret_20d",
            group_col="group",
            top_group=10,
            bottom_group=1,
        )

        backtest["group_returns"].to_csv(BACKTESTS_DIR / f"{model_name}_group_returns.csv", index=False)
        backtest["long_short_returns"].to_csv(BACKTESTS_DIR / f"{model_name}_long_short_returns.csv", index=False)
        backtest["top_group_returns"].to_csv(BACKTESTS_DIR / f"{model_name}_top_group_returns.csv", index=False)
        backtest["bottom_group_returns"].to_csv(BACKTESTS_DIR / f"{model_name}_bottom_group_returns.csv", index=False)

        summary_df = summarize_backtest_dict(
            backtest,
            periods_per_year=12,
            risk_free_rate=0.0,
        )
        summary_df["model_name"] = model_name
        summary_frames.append(summary_df)

        spread_df = compute_group_spread_table(
            signal_df=signal_df,
            target_col="fwd_ret_20d",
            group_col="group",
        )
        spread_df["model_name"] = model_name
        spread_frames.append(spread_df)

        print(f"Running IC evaluation for model: {model_name}")
        pred_ic_table, pred_ic_summary = build_single_factor_report(
            df=pred_df[["date", "ticker", pred_col, "fwd_ret_20d"]].rename(columns={pred_col: "score"}),
            factor_cols=["score"],
            target_col="fwd_ret_20d",
            method="spearman",
        )

        pred_ic_table.to_csv(TABLES_DIR / f"{model_name}_prediction_ic_table.csv", index=False)
        pred_ic_summary["model_name"] = model_name
        pred_ic_summary.to_csv(TABLES_DIR / f"{model_name}_prediction_ic_summary.csv", index=False)
        ic_summary_frames.append(pred_ic_summary)

    if summary_frames:
        final_summary = pd.concat(summary_frames, ignore_index=True)
        final_summary.to_csv(TABLES_DIR / "full_model_backtest_summary.csv", index=False)
    else:
        final_summary = pd.DataFrame()

    if spread_frames:
        final_spreads = pd.concat(spread_frames, ignore_index=True)
        final_spreads.to_csv(TABLES_DIR / "full_model_group_spread_summary.csv", index=False)
    else:
        final_spreads = pd.DataFrame()

    if metadata_frames:
        final_metadata = pd.concat(metadata_frames, ignore_index=True)
        final_metadata.to_csv(TABLES_DIR / "full_model_metadata_summary.csv", index=False)
    else:
        final_metadata = pd.DataFrame()

    if ic_summary_frames:
        final_ic_summary = pd.concat(ic_summary_frames, ignore_index=True)
        final_ic_summary.to_csv(TABLES_DIR / "full_model_prediction_ic_summary.csv", index=False)
    else:
        final_ic_summary = pd.DataFrame()

    print("Full research pipeline finished.")
    print("Saved summary files:")
    print(TABLES_DIR / "full_model_backtest_summary.csv")
    print(TABLES_DIR / "full_model_group_spread_summary.csv")
    print(TABLES_DIR / "full_model_metadata_summary.csv")
    print(TABLES_DIR / "full_model_prediction_ic_summary.csv")


if __name__ == "__main__":
    main()