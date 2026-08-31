from __future__ import annotations

import pandas as pd

from src.evaluation.ic_metrics import build_single_factor_report
from src.models.rolling_trainer import rolling_train_predict
from src.portfolio.backtest_engine import build_group_backtest_panel, compute_group_spread_table
from src.portfolio.portfolio_metrics import summarize_backtest_dict
from src.portfolio.signal_builder import build_portfolio_signal_panel
from src.preprocessing.normalize import get_factor_columns
from src.preprocessing.target_builder import build_model_dataset
from src.utils.config import LOOKBACK_WINDOW, REBALANCE_FREQ
from src.utils.paths import BACKTESTS_DIR, DIAGNOSTICS_DIR, PROCESSED_DATA_DIR, TABLES_DIR, ensure_directories
from sklearn.metrics import r2_score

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

    print("Running purged XGBoost...")
    result = rolling_train_predict(
        df=model_df,
        factor_cols=factor_cols,
        target_col="fwd_ret_20d",
        model_name="xgboost",
        lookback_window=LOOKBACK_WINDOW,
        rebalance_freq=REBALANCE_FREQ,
        min_train_rows=500,
        prediction_col="xgboost_purged_pred",
        model_params={
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
    )

    pred_df = result["predictions"]
    coef_df = result["coefficients"]
    meta_df = result["metadata"]

    if pred_df.empty:
        print("No predictions generated. Please check metadata/output.")
        return

    # ---------------------------------------------------------
    # Save model outputs immediately
    # ---------------------------------------------------------

    pred_df.to_parquet(
        DIAGNOSTICS_DIR / "xgboost_purged_predictions.parquet",
        index=False,
    )

    coef_df.to_csv(
        DIAGNOSTICS_DIR / "xgboost_purged_coefficients.csv",
        index=False,
    )

    meta_df.to_csv(
        DIAGNOSTICS_DIR / "xgboost_purged_metadata.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # OOS R2 diagnostics
    # ---------------------------------------------------------

    valid_oos = pred_df[
        ["xgboost_purged_pred", "fwd_ret_20d"]
    ].dropna()

    pooled_oos_r2 = r2_score(
        valid_oos["fwd_ret_20d"],
        valid_oos["xgboost_purged_pred"],
    )

    print("Pooled OOS R2:", pooled_oos_r2)

    # Per-rebalance-date OOS R2
    oos_r2_records = []

    for reb_date, group in pred_df.groupby("date"):
        valid = group[
            ["xgboost_purged_pred", "fwd_ret_20d"]
        ].dropna()

        if len(valid) < 2:
            continue

        test_r2 = r2_score(
            valid["fwd_ret_20d"],
            valid["xgboost_purged_pred"],
        )

        oos_r2_records.append(
            {
                "rebalance_date": reb_date,
                "test_r2": test_r2,
                "test_rows": len(valid),
            }
        )

    oos_r2_df = pd.DataFrame(oos_r2_records)

    oos_r2_df.to_csv(
        DIAGNOSTICS_DIR / "xgboost_purged_oos_r2_by_date.csv",
        index=False,
    )

    # Compare train R2 from metadata with OOS test R2
    r2_comparison = meta_df.merge(
        oos_r2_df,
        on="rebalance_date",
        how="left",
    )

    r2_comparison.to_csv(
        DIAGNOSTICS_DIR / "xgboost_purged_train_test_r2.csv",
        index=False,
    )

    # Save pooled OOS R2
    pd.DataFrame(
        [{
            "model": "xgboost_purged",
            "pooled_oos_r2": pooled_oos_r2,
        }]
    ).to_csv(
        TABLES_DIR / "xgboost_purged_oos_r2_summary.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Signal construction
    # ---------------------------------------------------------

    print("Building purged XGBoost signal panel...")

    signal_df = build_portfolio_signal_panel(
        df=pred_df[
            ["date", "ticker", "xgboost_purged_pred", "fwd_ret_20d"]
        ].copy(),
        score_col="xgboost_purged_pred",
        n_groups=10,
        top_group=10,
        bottom_group=1,
    )

    signal_df.to_parquet(
        BACKTESTS_DIR / "xgboost_purged_signal_panel.parquet",
        index=False,
    )

    # ---------------------------------------------------------
    # Backtest
    # ---------------------------------------------------------

    print("Running purged XGBoost backtest...")

    backtest = build_group_backtest_panel(
        signal_df=signal_df,
        target_col="fwd_ret_20d",
        group_col="group",
        top_group=10,
        bottom_group=1,
    )

    backtest["group_returns"].to_csv(
        BACKTESTS_DIR / "xgboost_purged_group_returns.csv",
        index=False,
    )

    backtest["long_short_returns"].to_csv(
        BACKTESTS_DIR / "xgboost_purged_long_short_returns.csv",
        index=False,
    )

    backtest["top_group_returns"].to_csv(
        BACKTESTS_DIR / "xgboost_purged_top_group_returns.csv",
        index=False,
    )

    backtest["bottom_group_returns"].to_csv(
        BACKTESTS_DIR / "xgboost_purged_bottom_group_returns.csv",
        index=False,
    )

    summary_df = summarize_backtest_dict(
        backtest,
        periods_per_year=12,
        risk_free_rate=0.0,
    )

    summary_df.to_csv(
        TABLES_DIR / "xgboost_purged_backtest_summary.csv",
        index=False,
    )

    spread_df = compute_group_spread_table(
        signal_df=signal_df,
        target_col="fwd_ret_20d",
        group_col="group",
    )

    spread_df.to_csv(
        TABLES_DIR / "xgboost_purged_group_spread_table.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # IC evaluation
    # ---------------------------------------------------------

    print("Running IC evaluation on purged XGBoost prediction...")

    pred_ic_table, pred_ic_summary = build_single_factor_report(
        df=pred_df[
            ["date", "ticker", "xgboost_purged_pred", "fwd_ret_20d"]
        ].rename(
            columns={"xgboost_purged_pred": "score"}
        ),
        factor_cols=["score"],
        target_col="fwd_ret_20d",
        method="spearman",
    )

    pred_ic_table.to_csv(
        TABLES_DIR / "xgboost_purged_prediction_ic_table.csv",
        index=False,
    )

    pred_ic_summary.to_csv(
        TABLES_DIR / "xgboost_purged_prediction_ic_summary.csv",
        index=False,
    )

    print("Purged XGBoost pipeline finished.")
    print("Saved files:")
    print(TABLES_DIR / "xgboost_purged_backtest_summary.csv")
    print(TABLES_DIR / "xgboost_purged_group_spread_table.csv")
    print(TABLES_DIR / "xgboost_purged_prediction_ic_summary.csv")
    print(TABLES_DIR / "xgboost_purged_oos_r2_summary.csv")
    print(DIAGNOSTICS_DIR / "xgboost_purged_train_test_r2.csv")


if __name__ == "__main__":
    main()