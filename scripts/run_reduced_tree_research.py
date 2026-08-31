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


TARGET_COL = "fwd_ret_20d"


# ============================================================
# Reduced feature sets
# ============================================================

# Conservative reduced set:
# Keep factors with stronger standalone/incremental/stability evidence.
FEATURES_8 = [
    "mom_12m_1m",
    "mom_6m_1m",
    "mom_3m_1m",
    "rev_5d",
    "vol_20d",
    "vol_60d",
    "atr_14",
    "bollinger_pos_20",
]


# More aggressive reduced set.
FEATURES_5 = [
    "mom_12m_1m",
    "mom_3m_1m",
    "vol_20d",
    "vol_60d",
    "atr_14",
]


# ============================================================
# Models
# ============================================================

MODEL_SPECS = {
    "rf_8": {
        "model_name": "random_forest",
        "factor_cols": FEATURES_8,
        "model_params": {
            "n_estimators": 200,
            "max_depth": 5,
            "min_samples_leaf": 5,
        },
    },

    "rf_5": {
        "model_name": "random_forest",
        "factor_cols": FEATURES_5,
        "model_params": {
            "n_estimators": 200,
            "max_depth": 5,
            "min_samples_leaf": 5,
        },
    },

    "xgb_8": {
        "model_name": "xgboost",
        "factor_cols": FEATURES_8,
        "model_params": {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
    },

    "xgb_5": {
        "model_name": "xgboost",
        "factor_cols": FEATURES_5,
        "model_params": {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
    },
}


# ============================================================
# Helper functions
# ============================================================

def get_ic_summary_values(
    ic_summary: pd.DataFrame,
) -> dict:
    """
    Extract IC statistics from build_single_factor_report().
    """

    if ic_summary.empty:
        return {
            "n_obs": np.nan,
            "mean_ic": np.nan,
            "std_ic": np.nan,
            "icir": np.nan,
            "t_stat": np.nan,
            "hit_ratio": np.nan,
        }

    row = ic_summary.iloc[0]

    return {
        "n_obs": row.get("n_obs", np.nan),
        "mean_ic": row.get("mean_ic", np.nan),
        "std_ic": row.get("std_ic", np.nan),
        "icir": row.get("icir", np.nan),
        "t_stat": row.get("t_stat", np.nan),
        "hit_ratio": row.get("hit_ratio", np.nan),
    }


def evaluate_prediction_ic(
    pred_df: pd.DataFrame,
    prediction_col: str,
    target_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate cross-sectional Spearman IC of model predictions.
    """

    ic_table, ic_summary = build_single_factor_report(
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
                prediction_col: "score",
            }
        )
        .copy(),
        factor_cols=["score"],
        target_col=target_col,
        method="spearman",
    )

    return ic_table, ic_summary


def compute_pooled_oos_r2(
    pred_df: pd.DataFrame,
    prediction_col: str,
    target_col: str,
) -> float:
    """
    Compute pooled OOS R² using every prediction row.
    """

    valid = pred_df[
        [
            prediction_col,
            target_col,
        ]
    ].dropna()

    if len(valid) < 2:
        return np.nan

    return r2_score(
        valid[target_col],
        valid[prediction_col],
    )


def extract_train_r2_stats(
    meta_df: pd.DataFrame,
) -> dict:
    """
    Extract training R² statistics from rolling metadata.
    """

    if "metric_train_r2" in meta_df.columns:
        values = (
            meta_df["metric_train_r2"]
            .dropna()
        )

    elif "metric_r2" in meta_df.columns:
        values = (
            meta_df["metric_r2"]
            .dropna()
        )

    else:
        return {
            "mean_train_r2": np.nan,
            "median_train_r2": np.nan,
            "min_train_r2": np.nan,
            "max_train_r2": np.nan,
        }

    if values.empty:
        return {
            "mean_train_r2": np.nan,
            "median_train_r2": np.nan,
            "min_train_r2": np.nan,
            "max_train_r2": np.nan,
        }

    return {
        "mean_train_r2": values.mean(),
        "median_train_r2": values.median(),
        "min_train_r2": values.min(),
        "max_train_r2": values.max(),
    }


def extract_long_short_summary(
    summary_df: pd.DataFrame,
) -> dict:
    """
    Extract the long-short row from summarize_backtest_dict().

    If no explicit strategy-name column is found,
    use the first row as fallback.
    """

    if summary_df.empty:
        return {}

    selected_row = summary_df.iloc[0]

    possible_name_cols = [
        "portfolio",
        "strategy",
        "series",
        "name",
        "portfolio_name",
    ]

    for col in possible_name_cols:

        if col not in summary_df.columns:
            continue

        normalized = (
            summary_df[col]
            .astype(str)
            .str.lower()
            .str.replace("-", "_", regex=False)
        )

        mask = normalized.str.contains(
            "long_short|long short",
            regex=True,
        )

        if mask.any():
            selected_row = (
                summary_df.loc[mask].iloc[0]
            )

        break

    output = {}

    for col in summary_df.columns:
        value = selected_row[col]

        if isinstance(
            value,
            (int, float, np.integer, np.floating),
        ):
            output[f"bt_{col}"] = value

    return output


def validate_feature_sets(
    available_factors: list[str],
) -> None:
    """
    Make sure every requested reduced feature exists.
    """

    available = set(available_factors)

    requested = set(
        FEATURES_8 + FEATURES_5
    )

    missing = requested - available

    if missing:
        raise ValueError(
            "The following reduced features "
            "were not found in factor_df:\n"
            f"{sorted(missing)}"
        )


# ============================================================
# Main
# ============================================================

def main() -> None:

    ensure_directories()

    # ========================================================
    # 1. Load clean lagged factors + targets
    # ========================================================

    print(
        "Loading normalized factors and targets..."
    )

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

    all_factor_cols = get_factor_columns(
        factor_df
    )

    print(
        f"Total available factors: "
        f"{len(all_factor_cols)}"
    )

    validate_feature_sets(
        all_factor_cols
    )

    # ========================================================
    # 2. Build model dataset
    # ========================================================

    print(
        "Building model dataset..."
    )

    model_df = build_model_dataset(
        factor_df=factor_df,
        target_df=target_df,
        target_col=TARGET_COL,
    )

    comparison_records = []

    # ========================================================
    # 3. Run four controlled experiments
    # ========================================================

    for experiment_name, spec in MODEL_SPECS.items():

        print(
            "\n"
            + "=" * 90
        )

        print(
            f"RUNNING {experiment_name.upper()}"
        )

        print(
            "=" * 90
        )

        model_name = spec["model_name"]
        factor_cols = spec["factor_cols"]
        model_params = spec["model_params"]

        prediction_col = (
            f"{experiment_name}_pred"
        )

        print(
            f"Model: {model_name}"
        )

        print(
            f"Number of factors: "
            f"{len(factor_cols)}"
        )

        print(
            "Factors:"
        )

        for factor in factor_cols:
            print(
                f"  - {factor}"
            )

        # ====================================================
        # Rolling model
        # ====================================================

        result = rolling_train_predict(
            df=model_df,
            factor_cols=factor_cols,
            target_col=TARGET_COL,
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

            print(
                f"\nERROR: No predictions generated "
                f"for {experiment_name}."
            )

            print(
                meta_df.to_string()
            )

            continue

        # ====================================================
        # Save prediction / metadata
        # ====================================================

        pred_df.to_parquet(
            DIAGNOSTICS_DIR
            / f"{experiment_name}_predictions.parquet",
            index=False,
        )

        meta_df.to_csv(
            DIAGNOSTICS_DIR
            / f"{experiment_name}_metadata.csv",
            index=False,
        )

        # ====================================================
        # IC evaluation
        # ====================================================

        print(
            f"\nEvaluating IC for "
            f"{experiment_name}..."
        )

        ic_table, ic_summary = (
            evaluate_prediction_ic(
                pred_df=pred_df,
                prediction_col=prediction_col,
                target_col=TARGET_COL,
            )
        )

        ic_values = (
            get_ic_summary_values(
                ic_summary
            )
        )

        ic_table.to_csv(
            TABLES_DIR
            / f"{experiment_name}_prediction_ic_table.csv",
            index=False,
        )

        ic_summary.to_csv(
            TABLES_DIR
            / f"{experiment_name}_prediction_ic_summary.csv",
            index=False,
        )

        print(
            f"Mean IC: "
            f"{ic_values['mean_ic']:.6f}"
        )

        print(
            f"ICIR: "
            f"{ic_values['icir']:.6f}"
        )

        print(
            f"T-stat: "
            f"{ic_values['t_stat']:.6f}"
        )

        print(
            f"Hit ratio: "
            f"{ic_values['hit_ratio']:.4f}"
        )

        # ====================================================
        # Signal panel
        # ====================================================

        print(
            f"\nBuilding portfolio signal "
            f"for {experiment_name}..."
        )

        signal_df = build_portfolio_signal_panel(
            df=pred_df[
                [
                    "date",
                    "ticker",
                    prediction_col,
                    TARGET_COL,
                ]
            ].copy(),
            score_col=prediction_col,
            n_groups=10,
            top_group=10,
            bottom_group=1,
        )

        signal_df.to_parquet(
            BACKTESTS_DIR
            / f"{experiment_name}_signal_panel.parquet",
            index=False,
        )

        # ====================================================
        # Backtest
        # ====================================================

        print(
            f"Running backtest for "
            f"{experiment_name}..."
        )

        backtest = build_group_backtest_panel(
            signal_df=signal_df,
            target_col=TARGET_COL,
            group_col="group",
            top_group=10,
            bottom_group=1,
        )

        backtest["group_returns"].to_csv(
            BACKTESTS_DIR
            / f"{experiment_name}_group_returns.csv",
            index=False,
        )

        backtest["long_short_returns"].to_csv(
            BACKTESTS_DIR
            / f"{experiment_name}_long_short_returns.csv",
            index=False,
        )

        backtest["top_group_returns"].to_csv(
            BACKTESTS_DIR
            / f"{experiment_name}_top_group_returns.csv",
            index=False,
        )

        backtest["bottom_group_returns"].to_csv(
            BACKTESTS_DIR
            / f"{experiment_name}_bottom_group_returns.csv",
            index=False,
        )

        backtest_summary = (
            summarize_backtest_dict(
                backtest,
                periods_per_year=12,
                risk_free_rate=0.0,
            )
        )

        backtest_summary.to_csv(
            TABLES_DIR
            / f"{experiment_name}_backtest_summary.csv",
            index=False,
        )

        spread_table = (
            compute_group_spread_table(
                signal_df=signal_df,
                target_col=TARGET_COL,
                group_col="group",
            )
        )

        spread_table.to_csv(
            TABLES_DIR
            / f"{experiment_name}_group_spread_table.csv",
            index=False,
        )

        # ====================================================
        # OOS R²
        # ====================================================

        pooled_oos_r2 = (
            compute_pooled_oos_r2(
                pred_df=pred_df,
                prediction_col=prediction_col,
                target_col=TARGET_COL,
            )
        )

        # ====================================================
        # Training R²
        # ====================================================

        train_r2_stats = (
            extract_train_r2_stats(
                meta_df
            )
        )

        # ====================================================
        # Build comparison row
        # ====================================================

        record = {
            "experiment": experiment_name,
            "model": model_name,
            "n_factors": len(
                factor_cols
            ),
            "factors": "|".join(
                factor_cols
            ),

            "mean_ic": (
                ic_values["mean_ic"]
            ),
            "std_ic": (
                ic_values["std_ic"]
            ),
            "icir": (
                ic_values["icir"]
            ),
            "ic_t_stat": (
                ic_values["t_stat"]
            ),
            "ic_hit_ratio": (
                ic_values["hit_ratio"]
            ),
            "n_ic_periods": (
                ic_values["n_obs"]
            ),

            "pooled_oos_r2": (
                pooled_oos_r2
            ),
        }

        record.update(
            train_r2_stats
        )

        record.update(
            extract_long_short_summary(
                backtest_summary
            )
        )

        comparison_records.append(
            record
        )

        print(
            f"\n{experiment_name.upper()} "
            f"finished."
        )

    # ========================================================
    # 4. Combined comparison CSV
    # ========================================================

    comparison_df = pd.DataFrame(
        comparison_records
    )

    if not comparison_df.empty:

        comparison_df = (
            comparison_df
            .sort_values(
                "mean_ic",
                ascending=False,
            )
            .reset_index(drop=True)
        )

    comparison_path = (
        TABLES_DIR
        / "reduced_tree_model_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False,
    )

    # ========================================================
    # 5. Print concise comparison
    # ========================================================

    print(
        "\n"
        + "=" * 100
    )

    print(
        "FINAL REDUCED TREE MODEL COMPARISON"
    )

    print(
        "=" * 100
    )

    display_cols = [
        "experiment",
        "model",
        "n_factors",
        "mean_ic",
        "icir",
        "ic_t_stat",
        "ic_hit_ratio",
        "mean_train_r2",
        "pooled_oos_r2",
    ]

    available_display_cols = [
        col
        for col in display_cols
        if col in comparison_df.columns
    ]

    print(
        comparison_df[
            available_display_cols
        ].to_string(
            index=False
        )
    )

    print(
        "\nSaved comparison to:"
    )

    print(
        comparison_path
    )

    print(
        "\nReduced-feature tree research finished."
    )


if __name__ == "__main__":
    main()