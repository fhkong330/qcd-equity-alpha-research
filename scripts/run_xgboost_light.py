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

    print("Running light XGBoost...")
    result = rolling_train_predict(
        df=model_df,
        factor_cols=factor_cols,
        target_col="fwd_ret_20d",
        model_name="xgboost",
        lookback_window=LOOKBACK_WINDOW,
        rebalance_freq=REBALANCE_FREQ,
        min_train_rows=500,
        prediction_col="xgboost_light_pred",
        model_params={
            "n_estimators": 100,
            "learning_rate": 0.03,
            "max_depth": 3,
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

    pred_df.to_parquet(DIAGNOSTICS_DIR / "xgboost_light_predictions.parquet", index=False)
    coef_df.to_csv(DIAGNOSTICS_DIR / "xgboost_light_coefficients.csv", index=False)
    meta_df.to_csv(DIAGNOSTICS_DIR / "xgboost_light_metadata.csv", index=False)

    print("Building XGBoost light signal panel...")
    signal_df = build_portfolio_signal_panel(
        df=pred_df[["date", "ticker", "xgboost_light_pred", "fwd_ret_20d"]].copy(),
        score_col="xgboost_light_pred",
        n_groups=10,
        top_group=10,
        bottom_group=1,
    )
    signal_df.to_parquet(BACKTESTS_DIR / "xgboost_light_signal_panel.parquet", index=False)

    print("Running XGBoost light backtest...")
    backtest = build_group_backtest_panel(
        signal_df=signal_df,
        target_col="fwd_ret_20d",
        group_col="group",
        top_group=10,
        bottom_group=1,
    )

    backtest["group_returns"].to_csv(BACKTESTS_DIR / "xgboost_light_group_returns.csv", index=False)
    backtest["long_short_returns"].to_csv(BACKTESTS_DIR / "xgboost_light_long_short_returns.csv", index=False)
    backtest["top_group_returns"].to_csv(BACKTESTS_DIR / "xgboost_light_top_group_returns.csv", index=False)
    backtest["bottom_group_returns"].to_csv(BACKTESTS_DIR / "xgboost_light_bottom_group_returns.csv", index=False)

    summary_df = summarize_backtest_dict(backtest, periods_per_year=12, risk_free_rate=0.0)
    summary_df.to_csv(TABLES_DIR / "xgboost_light_backtest_summary.csv", index=False)

    spread_df = compute_group_spread_table(
        signal_df=signal_df,
        target_col="fwd_ret_20d",
        group_col="group",
    )
    spread_df.to_csv(TABLES_DIR / "xgboost_light_group_spread_table.csv", index=False)

    print("Running IC evaluation on XGBoost light prediction...")
    pred_ic_table, pred_ic_summary = build_single_factor_report(
        df=pred_df[["date", "ticker", "xgboost_light_pred", "fwd_ret_20d"]].rename(
            columns={"xgboost_light_pred": "score"}
        ),
        factor_cols=["score"],
        target_col="fwd_ret_20d",
        method="spearman",
    )
    pred_ic_table.to_csv(TABLES_DIR / "xgboost_light_prediction_ic_table.csv", index=False)
    pred_ic_summary.to_csv(TABLES_DIR / "xgboost_light_prediction_ic_summary.csv", index=False)

    print("XGBoost light pipeline finished.")
    print("Saved files:")
    print(TABLES_DIR / "xgboost_light_backtest_summary.csv")
    print(TABLES_DIR / "xgboost_light_group_spread_table.csv")
    print(TABLES_DIR / "xgboost_light_prediction_ic_summary.csv")


if __name__ == "__main__":
    main()