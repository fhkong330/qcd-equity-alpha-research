from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from src.evaluation.ic_metrics import build_single_factor_report
from src.models.rolling_trainer import rolling_train_predict
from src.portfolio.backtest_engine import (
    build_group_backtest_panel,
    compute_group_spread_table,
)
from src.portfolio.portfolio_metrics import summarize_backtest_dict
from src.portfolio.signal_builder import build_portfolio_signal_panel
from src.preprocessing.normalize import get_factor_columns
from src.preprocessing.target_builder import build_model_dataset
from src.utils.config import LOOKBACK_WINDOW, REBALANCE_FREQ
from src.utils.paths import (
    BACKTESTS_DIR,
    DIAGNOSTICS_DIR,
    PROCESSED_DATA_DIR,
    TABLES_DIR,
    ensure_directories,
)


MODEL_SPECS = {
    "ridge": {
        "alpha": 1.0,
    },
    "lasso": {
        "alpha": 0.001,
    },
    "elasticnet": {
        "alpha": 0.001,
        "l1_ratio": 0.5,
    },
}


def extract_ic_summary(
    pred_ic_summary: pd.DataFrame,
) -> dict:
    """
    Convert the one-factor IC summary into a flat dictionary.
    """
    if pred_ic_summary.empty:
        return {}

    row = pred_ic_summary.iloc[0]

    return {
        f"ic_{col}": row[col]
        for col in pred_ic_summary.columns
        if col != "factor"
    }


def extract_backtest_summary(
    summary_df: pd.DataFrame,
) -> dict:
    """
    Extract long-short backtest statistics.

    If the summary contains several portfolio rows, try to locate
    the long-short portfolio. Otherwise use the first row.
    """
    if summary_df.empty:
        return {}

    selected = summary_df.iloc[0]

    # Try to identify a column describing the portfolio / strategy.
    possible_name_cols = [
        "portfolio",
        "strategy",
        "series",
        "name",
        "portfolio_name",
    ]

    for col in possible_name_cols:
        if col in summary_df.columns:
            mask = (
                summary_df[col]
                .astype(str)
                .str.lower()
                .str.replace("-", "_")
                .str.contains("long_short|long short", regex=True)
            )

            if mask.any():
                selected = summary_df.loc[mask].iloc[0]

            break

    result = {}

    for col in summary_df.columns:
        value = selected[col]

        if pd.api.types.is_number(value):
            result[f"bt_{col}"] = value

    return result


def compute_pooled_oos_r2(
    pred_df: pd.DataFrame,
    prediction_col: str,
    target_col: str,
) -> float:
    """
    Compute pooled out-of-sample R² across all prediction rows.
    """
    valid = pred_df[
        [prediction_col, target_col]
    ].dropna()

    if len(valid) < 2:
        return np.nan

    return r2_score(
        valid[target_col],
        valid[prediction_col],
    )


def extract_mean_train_r2(
    meta_df: pd.DataFrame,
) -> float:
    """
    Get mean in-sample training R² from model metadata.
    """
    if "metric_train_r2" in meta_df.columns:
        return meta_df["metric_train_r2"].mean()

    if "metric_r2" in meta_df.columns:
        return meta_df["metric_r2"].mean()

    return np.nan


def main() -> None:
    ensure_directories()

    # =========================================================
    # 1. Load current clean factor / target data
    # =========================================================

    print("Loading normalized factors and targets...")

    factor_df = pd.read_parquet(
        PROCESSED_DATA_DIR
        / "normalized_factors"
        / "normalized_factor_panel.parquet"
    )

    target_df = pd.read_parquet(
        PROCESSED_DATA_DIR
        / "targets"
        / "forward_returns.parquet"
    )

    factor_cols = get_factor_columns(factor_df)

    print(f"Number of factors: {len(factor_cols)}")

    # =========================================================
    # 2. Build model dataset
    # =========================================================

    print("Building model dataset...")

    model_df = build_model_dataset(
        factor_df=factor_df,
        target_df=target_df,
        target_col="fwd_ret_20d",
    )

    target_col = "fwd_ret_20d"

    comparison_records = []

    # =========================================================
    # 3. Run Ridge / Lasso / Elastic Net
    # =========================================================

    for model_name, model_params in MODEL_SPECS.items():

        print("\n" + "=" * 80)
        print(f"RUNNING {model_name.upper()}")
        print("=" * 80)

        prediction_col = f"{model_name}_pred"

        result = rolling_train_predict(
            df=model_df,
            factor_cols=factor_cols,
            target_col=target_col,
            model_name=model_name,
            lookback_window=LOOKBACK_WINDOW,
            rebalance_freq=REBALANCE_FREQ,
            min_train_rows=500,
            prediction_col=prediction_col,
            model_params=model_params,
        )

        pred_df = result["predictions"]
        meta_df = result["metadata"]

        if pred_df.empty:
            print(f"No predictions generated for {model_name}.")
            print(meta_df.to_string())
            continue

        # =====================================================
        # 4. Save predictions / coefficients / metadata
        # =====================================================

        pred_df.to_parquet(
            DIAGNOSTICS_DIR
            / f"{model_name}_predictions.parquet",
            index=False,
        )

        meta_df.to_csv(
            DIAGNOSTICS_DIR
            / f"{model_name}_metadata.csv",
            index=False,
        )

        # Linear models should normally return coefficients.
        coef_df = result.get("coefficients")

        if (
            coef_df is not None
            and isinstance(coef_df, pd.DataFrame)
            and not coef_df.empty
        ):
            coef_df.to_csv(
                DIAGNOSTICS_DIR
                / f"{model_name}_coefficients.csv",
                index=False,
            )

        # =====================================================
        # 5. Build portfolio signal
        # =====================================================

        print(f"Building {model_name} signal panel...")

        signal_df = build_portfolio_signal_panel(
            df=pred_df[
                [
                    "date",
                    "ticker",
                    prediction_col,
                    target_col,
                ]
            ].copy(),
            score_col=prediction_col,
            n_groups=10,
            top_group=10,
            bottom_group=1,
        )

        signal_df.to_parquet(
            BACKTESTS_DIR
            / f"{model_name}_signal_panel.parquet",
            index=False,
        )

        # =====================================================
        # 6. Backtest
        # =====================================================

        print(f"Running {model_name} backtest...")

        backtest = build_group_backtest_panel(
            signal_df=signal_df,
            target_col=target_col,
            group_col="group",
            top_group=10,
            bottom_group=1,
        )

        backtest["group_returns"].to_csv(
            BACKTESTS_DIR
            / f"{model_name}_group_returns.csv",
            index=False,
        )

        backtest["long_short_returns"].to_csv(
            BACKTESTS_DIR
            / f"{model_name}_long_short_returns.csv",
            index=False,
        )

        backtest["top_group_returns"].to_csv(
            BACKTESTS_DIR
            / f"{model_name}_top_group_returns.csv",
            index=False,
        )

        backtest["bottom_group_returns"].to_csv(
            BACKTESTS_DIR
            / f"{model_name}_bottom_group_returns.csv",
            index=False,
        )

        summary_df = summarize_backtest_dict(
            backtest,
            periods_per_year=12,
            risk_free_rate=0.0,
        )

        summary_df.to_csv(
            TABLES_DIR
            / f"{model_name}_backtest_summary.csv",
            index=False,
        )

        spread_table = compute_group_spread_table(
            signal_df=signal_df,
            target_col=target_col,
            group_col="group",
        )

        spread_table.to_csv(
            TABLES_DIR
            / f"{model_name}_group_spread_table.csv",
            index=False,
        )

        # =====================================================
        # 7. IC evaluation
        # =====================================================

        print(f"Running IC evaluation on {model_name} prediction...")

        pred_ic_table, pred_ic_summary = (
            build_single_factor_report(
                df=pred_df[
                    [
                        "date",
                        "ticker",
                        prediction_col,
                        target_col,
                    ]
                ]
                .rename(
                    columns={
                        prediction_col: "score"
                    }
                ),
                factor_cols=["score"],
                target_col=target_col,
                method="spearman",
            )
        )

        pred_ic_table.to_csv(
            TABLES_DIR
            / f"{model_name}_prediction_ic_table.csv",
            index=False,
        )

        pred_ic_summary.to_csv(
            TABLES_DIR
            / f"{model_name}_prediction_ic_summary.csv",
            index=False,
        )

        # =====================================================
        # 8. Extra train / OOS R² diagnostics
        # =====================================================

        mean_train_r2 = extract_mean_train_r2(
            meta_df
        )

        pooled_oos_r2 = compute_pooled_oos_r2(
            pred_df=pred_df,
            prediction_col=prediction_col,
            target_col=target_col,
        )

        # =====================================================
        # 9. Build one-row model summary
        # =====================================================

        model_record = {
            "model": model_name,
            "alpha": model_params.get(
                "alpha",
                np.nan,
            ),
            "l1_ratio": model_params.get(
                "l1_ratio",
                np.nan,
            ),
            "mean_train_r2": mean_train_r2,
            "pooled_oos_r2": pooled_oos_r2,
        }

        model_record.update(
            extract_ic_summary(
                pred_ic_summary
            )
        )

        model_record.update(
            extract_backtest_summary(
                summary_df
            )
        )

        comparison_records.append(
            model_record
        )

        print(
            f"{model_name.upper()} finished."
        )

    # =========================================================
    # 10. Final combined comparison CSV
    # =========================================================

    comparison_df = pd.DataFrame(
        comparison_records
    )

    # Sort by mean IC if we can identify the IC column.
    mean_ic_candidates = [
        "ic_mean_ic",
        "ic_ic_mean",
        "ic_mean",
    ]

    for col in mean_ic_candidates:
        if col in comparison_df.columns:
            comparison_df = (
                comparison_df
                .sort_values(
                    col,
                    ascending=False,
                )
                .reset_index(drop=True)
            )
            break

    comparison_path = (
        TABLES_DIR
        / "regularized_linear_model_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False,
    )

    print("\n" + "=" * 80)
    print("FINAL REGULARIZED LINEAR MODEL COMPARISON")
    print("=" * 80)

    print(
        comparison_df.to_string(
            index=False
        )
    )

    print(
        "\nSaved combined comparison to:"
    )
    print(comparison_path)

    print(
        "\nRegularized linear research finished."
    )


if __name__ == "__main__":
    main()