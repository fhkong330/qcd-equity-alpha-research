from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.ic_metrics import build_single_factor_report
from src.models.rolling_trainer import rolling_train_predict
from src.preprocessing.normalize import get_factor_columns
from src.preprocessing.target_builder import build_model_dataset
from src.utils.config import LOOKBACK_WINDOW, REBALANCE_FREQ
from src.utils.paths import (
    DIAGNOSTICS_DIR,
    PROCESSED_DATA_DIR,
    TABLES_DIR,
    ensure_directories,
)


TARGET_COL = "fwd_ret_20d"


def get_ic_summary_values(
    ic_summary: pd.DataFrame,
) -> dict:
    """
    Extract IC summary statistics from build_single_factor_report().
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


def compute_standalone_factor_ic(
    model_df: pd.DataFrame,
    factor_cols: list[str],
    target_col: str,
) -> pd.DataFrame:
    """
    Compute standalone cross-sectional IC statistics
    for every factor against the 20-day forward return.
    """

    records = []

    print("\n" + "=" * 80)
    print("STEP 1: STANDALONE FACTOR IC")
    print("=" * 80)

    for i, factor in enumerate(
        factor_cols,
        start=1,
    ):
        print(
            f"[{i}/{len(factor_cols)}] "
            f"Evaluating standalone IC: {factor}"
        )

        factor_ic_table, factor_ic_summary = (
            build_single_factor_report(
                df=model_df[
                    [
                        "date",
                        "ticker",
                        factor,
                        target_col,
                    ]
                ].copy(),
                factor_cols=[factor],
                target_col=target_col,
                method="spearman",
            )
        )

        values = get_ic_summary_values(
            factor_ic_summary
        )

        record = {
            "factor": factor,
            "standalone_n_obs": values["n_obs"],
            "standalone_mean_ic": values["mean_ic"],
            "standalone_std_ic": values["std_ic"],
            "standalone_icir": values["icir"],
            "standalone_t_stat": values["t_stat"],
            "standalone_hit_ratio": values["hit_ratio"],
        }

        records.append(record)

        factor_ic_table.to_csv(
            TABLES_DIR
            / f"factor_ic_{factor}.csv",
            index=False,
        )

    return pd.DataFrame(records)


def run_full_ols(
    model_df: pd.DataFrame,
    factor_cols: list[str],
    target_col: str,
) -> tuple[
    dict,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Run the full OLS model using all factors.

    Returns:
        baseline_ic_values
        predictions
        coefficients
        metadata
    """

    print("\n" + "=" * 80)
    print("STEP 2: FULL 15-FACTOR OLS BASELINE")
    print("=" * 80)

    result = rolling_train_predict(
        df=model_df,
        factor_cols=factor_cols,
        target_col=target_col,
        model_name="ols",
        lookback_window=LOOKBACK_WINDOW,
        rebalance_freq=REBALANCE_FREQ,
        min_train_rows=500,
        prediction_col="ols_full_pred",
        model_params={},
    )

    pred_df = result["predictions"]
    coef_df = result["coefficients"]
    meta_df = result["metadata"]

    if pred_df.empty:
        raise RuntimeError(
            "Full OLS generated no predictions.\n"
            + meta_df.to_string()
        )

    ic_table, ic_summary = evaluate_prediction_ic(
        pred_df=pred_df,
        prediction_col="ols_full_pred",
        target_col=target_col,
    )

    baseline_ic_values = get_ic_summary_values(
        ic_summary
    )

    print("\nFull OLS baseline:")
    print(
        f"Mean IC: "
        f"{baseline_ic_values['mean_ic']:.6f}"
    )
    print(
        f"ICIR: "
        f"{baseline_ic_values['icir']:.6f}"
    )
    print(
        f"T-stat: "
        f"{baseline_ic_values['t_stat']:.6f}"
    )
    print(
        f"Hit ratio: "
        f"{baseline_ic_values['hit_ratio']:.4f}"
    )

    pred_df.to_parquet(
        DIAGNOSTICS_DIR
        / "factor_attribution_full_ols_predictions.parquet",
        index=False,
    )

    coef_df.to_csv(
        DIAGNOSTICS_DIR
        / "factor_attribution_full_ols_coefficients.csv",
        index=False,
    )

    meta_df.to_csv(
        DIAGNOSTICS_DIR
        / "factor_attribution_full_ols_metadata.csv",
        index=False,
    )

    ic_table.to_csv(
        TABLES_DIR
        / "factor_attribution_full_ols_ic_table.csv",
        index=False,
    )

    ic_summary.to_csv(
        TABLES_DIR
        / "factor_attribution_full_ols_ic_summary.csv",
        index=False,
    )

    return (
        baseline_ic_values,
        pred_df,
        coef_df,
        meta_df,
    )


def summarize_ols_coefficients(
    coef_df: pd.DataFrame,
    factor_cols: list[str],
) -> pd.DataFrame:
    """
    Summarize rolling OLS coefficients for each factor.

    coefficient_sign_stability measures the fraction
    of rolling windows in which the coefficient has
    the same sign as its mean coefficient.
    """

    coef_data = coef_df[
        coef_df["factor"].isin(
            factor_cols
        )
    ].copy()

    records = []

    for factor in factor_cols:
        factor_coef = coef_data[
            coef_data["factor"] == factor
        ]["coefficient"].dropna()

        if factor_coef.empty:
            records.append(
                {
                    "factor": factor,
                    "mean_beta": np.nan,
                    "median_beta": np.nan,
                    "mean_abs_beta": np.nan,
                    "beta_std": np.nan,
                    "positive_beta_ratio": np.nan,
                    "negative_beta_ratio": np.nan,
                    "beta_sign_stability": np.nan,
                }
            )
            continue

        mean_beta = factor_coef.mean()

        positive_ratio = (
            factor_coef > 0
        ).mean()

        negative_ratio = (
            factor_coef < 0
        ).mean()

        if mean_beta > 0:
            sign_stability = positive_ratio
        elif mean_beta < 0:
            sign_stability = negative_ratio
        else:
            sign_stability = np.nan

        records.append(
            {
                "factor": factor,
                "mean_beta": mean_beta,
                "median_beta": factor_coef.median(),
                "mean_abs_beta": factor_coef.abs().mean(),
                "beta_std": factor_coef.std(
                    ddof=1
                ),
                "positive_beta_ratio": positive_ratio,
                "negative_beta_ratio": negative_ratio,
                "beta_sign_stability": sign_stability,
            }
        )

    return pd.DataFrame(records)


def run_leave_one_out_ablation(
    model_df: pd.DataFrame,
    factor_cols: list[str],
    target_col: str,
    baseline_mean_ic: float,
) -> pd.DataFrame:
    """
    Remove one factor at a time and rerun the exact
    same rolling OLS framework.

    delta_ic is defined as:

        full_model_IC - ablated_model_IC

    Therefore:
        delta_ic > 0:
            removing the factor hurts performance

        delta_ic ~ 0:
            little incremental contribution

        delta_ic < 0:
            removing the factor improves performance
    """

    records = []

    print("\n" + "=" * 80)
    print("STEP 3: LEAVE-ONE-FACTOR-OUT OLS ABLATION")
    print("=" * 80)

    for i, removed_factor in enumerate(
        factor_cols,
        start=1,
    ):
        print(
            "\n"
            f"[{i}/{len(factor_cols)}] "
            f"Removing: {removed_factor}"
        )

        reduced_factor_cols = [
            factor
            for factor in factor_cols
            if factor != removed_factor
        ]

        prediction_col = (
            f"ols_without_{removed_factor}_pred"
        )

        result = rolling_train_predict(
            df=model_df,
            factor_cols=reduced_factor_cols,
            target_col=target_col,
            model_name="ols",
            lookback_window=LOOKBACK_WINDOW,
            rebalance_freq=REBALANCE_FREQ,
            min_train_rows=500,
            prediction_col=prediction_col,
            model_params={},
        )

        pred_df = result["predictions"]
        meta_df = result["metadata"]

        if pred_df.empty:
            print(
                f"WARNING: No predictions generated "
                f"without {removed_factor}."
            )

            records.append(
                {
                    "factor": removed_factor,
                    "ablation_mean_ic": np.nan,
                    "ablation_icir": np.nan,
                    "ablation_t_stat": np.nan,
                    "ablation_hit_ratio": np.nan,
                    "delta_ic": np.nan,
                }
            )

            continue

        ic_table, ic_summary = (
            evaluate_prediction_ic(
                pred_df=pred_df,
                prediction_col=prediction_col,
                target_col=target_col,
            )
        )

        ic_values = get_ic_summary_values(
            ic_summary
        )

        ablation_mean_ic = (
            ic_values["mean_ic"]
        )

        delta_ic = (
            baseline_mean_ic
            - ablation_mean_ic
        )

        print(
            f"Without {removed_factor}: "
            f"IC = {ablation_mean_ic:.6f} | "
            f"Delta IC = {delta_ic:+.6f}"
        )

        records.append(
            {
                "factor": removed_factor,
                "ablation_mean_ic": (
                    ablation_mean_ic
                ),
                "ablation_icir": (
                    ic_values["icir"]
                ),
                "ablation_t_stat": (
                    ic_values["t_stat"]
                ),
                "ablation_hit_ratio": (
                    ic_values["hit_ratio"]
                ),
                "delta_ic": delta_ic,
            }
        )

        ic_summary.to_csv(
            TABLES_DIR
            / (
                "ablation_without_"
                f"{removed_factor}_ic_summary.csv"
            ),
            index=False,
        )

    return pd.DataFrame(records)


def classify_factor(
    standalone_mean_ic: float,
    delta_ic: float,
) -> str:
    """
    Simple descriptive classification.

    This is a diagnostic label, not an automatic
    production feature-selection rule.
    """

    if pd.isna(
        standalone_mean_ic
    ) or pd.isna(
        delta_ic
    ):
        return "unknown"

    abs_ic = abs(
        standalone_mean_ic
    )

    if delta_ic > 0.005:
        if abs_ic >= 0.02:
            return "strong_incremental"
        return "weak_standalone_but_incremental"

    if delta_ic < -0.005:
        return "potentially_harmful"

    if abs_ic >= 0.02:
        return "standalone_signal_but_redundant"

    return "weak_or_redundant"


def main() -> None:
    ensure_directories()

    # =========================================================
    # Load clean lagged factor data and target
    # =========================================================

    print(
        "Loading normalized factors "
        "and targets..."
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

    factor_cols = get_factor_columns(
        factor_df
    )

    print(
        f"Number of factors: "
        f"{len(factor_cols)}"
    )

    print(
        "\nFactors:"
    )

    for factor in factor_cols:
        print(
            f"  - {factor}"
        )

    # =========================================================
    # Build model dataset
    # =========================================================

    print(
        "\nBuilding model dataset..."
    )

    model_df = build_model_dataset(
        factor_df=factor_df,
        target_df=target_df,
        target_col=TARGET_COL,
    )

    # =========================================================
    # STEP 1: Standalone factor IC
    # =========================================================

    standalone_df = (
        compute_standalone_factor_ic(
            model_df=model_df,
            factor_cols=factor_cols,
            target_col=TARGET_COL,
        )
    )

    standalone_df.to_csv(
        TABLES_DIR
        / "factor_standalone_20d_ic_summary.csv",
        index=False,
    )

    # =========================================================
    # STEP 2: Full OLS baseline
    # =========================================================

    (
        baseline_ic_values,
        full_pred_df,
        full_coef_df,
        full_meta_df,
    ) = run_full_ols(
        model_df=model_df,
        factor_cols=factor_cols,
        target_col=TARGET_COL,
    )

    baseline_mean_ic = (
        baseline_ic_values["mean_ic"]
    )

    # =========================================================
    # Coefficient stability
    # =========================================================

    coefficient_summary_df = (
        summarize_ols_coefficients(
            coef_df=full_coef_df,
            factor_cols=factor_cols,
        )
    )

    coefficient_summary_df.to_csv(
        TABLES_DIR
        / "factor_ols_coefficient_summary.csv",
        index=False,
    )

    # =========================================================
    # STEP 3: OLS ablation
    # =========================================================

    ablation_df = (
        run_leave_one_out_ablation(
            model_df=model_df,
            factor_cols=factor_cols,
            target_col=TARGET_COL,
            baseline_mean_ic=(
                baseline_mean_ic
            ),
        )
    )

    ablation_df.to_csv(
        TABLES_DIR
        / "factor_ablation_summary.csv",
        index=False,
    )

    # =========================================================
    # STEP 4: Combine everything
    # =========================================================

    final_df = standalone_df.merge(
        coefficient_summary_df,
        on="factor",
        how="left",
    )

    final_df = final_df.merge(
        ablation_df,
        on="factor",
        how="left",
    )

    final_df[
        "full_model_mean_ic"
    ] = baseline_mean_ic

    final_df[
        "factor_classification"
    ] = final_df.apply(
        lambda row: classify_factor(
            standalone_mean_ic=row[
                "standalone_mean_ic"
            ],
            delta_ic=row[
                "delta_ic"
            ],
        ),
        axis=1,
    )

    # Most important factors first:
    # larger positive delta IC means removing
    # the factor hurts the full model more.
    final_df = (
        final_df.sort_values(
            "delta_ic",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    # =========================================================
    # Save final attribution table
    # =========================================================

    final_path = (
        TABLES_DIR
        / "factor_attribution_summary.csv"
    )

    final_df.to_csv(
        final_path,
        index=False,
    )

    # =========================================================
    # Print concise result
    # =========================================================

    print("\n" + "=" * 100)
    print("FINAL FACTOR ATTRIBUTION SUMMARY")
    print("=" * 100)

    display_cols = [
        "factor",
        "standalone_mean_ic",
        "standalone_icir",
        "mean_beta",
        "beta_sign_stability",
        "ablation_mean_ic",
        "delta_ic",
        "factor_classification",
    ]

    print(
        final_df[
            display_cols
        ].to_string(
            index=False
        )
    )

    print("\nFull-model baseline:")
    print(
        f"Mean IC = "
        f"{baseline_mean_ic:.6f}"
    )

    print(
        "\nSaved final summary to:"
    )
    print(
        final_path
    )

    print(
        "\nFactor attribution research "
        "finished."
    )


if __name__ == "__main__":
    main()