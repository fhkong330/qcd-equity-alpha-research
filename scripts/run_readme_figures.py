from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.utils.paths import (
    BACKTESTS_DIR,
    TABLES_DIR,
    ensure_directories,
)


# ============================================================
# Output directory
# ============================================================

FIGURES_DIR = Path("outputs") / "figures"


# ============================================================
# Helpers
# ============================================================

def ensure_figure_directory() -> None:
    """
    Create the README figure directory if it does not exist.
    """
    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


def save_figure(
    filename: str,
) -> None:
    """
    Save the current matplotlib figure.
    """
    output_path = (
        FIGURES_DIR
        / filename
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Saved figure: {output_path}"
    )


# ============================================================
# Figure 1
# Clean model IC comparison
# ============================================================

def plot_clean_model_ic_comparison() -> None:
    """
    Plot mean out-of-sample IC for the main clean models.

    The values are read from the corresponding
    prediction IC summary CSV files.
    """

    print(
        "\nCreating clean model IC comparison..."
    )

    model_files = {
        "OLS": (
            TABLES_DIR
            / "ols_prediction_ic_summary.csv"
        ),
        "Ridge": (
            TABLES_DIR
            / "ridge_prediction_ic_summary.csv"
        ),
        "Elastic Net": (
            TABLES_DIR
            / "elasticnet_prediction_ic_summary.csv"
        ),
        "Lasso": (
            TABLES_DIR
            / "lasso_prediction_ic_summary.csv"
        ),
        "Random Forest": (
            TABLES_DIR
            / "random_forest_purged_prediction_ic_summary.csv"
        ),
        "XGBoost": (
            TABLES_DIR
            / "xgboost_purged_prediction_ic_summary.csv"
        ),
    }

    records = []

    for model_name, file_path in model_files.items():

        if not file_path.exists():
            print(
                f"WARNING: Missing file for "
                f"{model_name}: {file_path}"
            )
            continue

        df = pd.read_csv(
            file_path
        )

        if df.empty:
            print(
                f"WARNING: Empty summary file: "
                f"{file_path}"
            )
            continue

        row = df.iloc[0]

        mean_ic = row.get(
            "mean_ic"
        )

        if pd.isna(mean_ic):
            print(
                f"WARNING: mean_ic missing for "
                f"{model_name}"
            )
            continue

        records.append(
            {
                "model": model_name,
                "mean_ic": mean_ic,
            }
        )

    if not records:
        print(
            "No clean model IC data found."
        )
        return

    plot_df = pd.DataFrame(
        records
    )

    plt.figure(
        figsize=(9, 5)
    )

    plt.bar(
        plot_df["model"],
        plot_df["mean_ic"],
    )

    plt.axhline(
        y=0,
        linewidth=1,
    )

    plt.title(
        "Clean Out-of-Sample Model Comparison"
    )

    plt.xlabel(
        "Model"
    )

    plt.ylabel(
        "Mean Spearman IC"
    )

    plt.xticks(
        rotation=20,
        ha="right",
    )

    for i, value in enumerate(
        plot_df["mean_ic"]
    ):
        plt.text(
            i,
            value,
            f"{value:.3f}",
            ha="center",
            va="bottom",
        )

    save_figure(
        "clean_model_ic_comparison.png"
    )


# ============================================================
# Figure 2
# OLS decile average returns
# ============================================================

def plot_ols_decile_returns() -> None:
    """
    Plot average realized 20-day return
    for each OLS prediction decile.
    """

    print(
        "\nCreating OLS decile return chart..."
    )

    file_path = (
        TABLES_DIR
        / "ols_group_spread_table.csv"
    )

    if not file_path.exists():
        print(
            f"WARNING: Missing file: "
            f"{file_path}"
        )
        return

    df = pd.read_csv(
        file_path
    )

    if df.empty:
        print(
            "OLS group spread table is empty."
        )
        return

    print(
        "OLS spread table columns:"
    )

    print(
        df.columns.tolist()
    )

    # Try to identify the group column
    group_candidates = [
        "group",
        "decile",
        "portfolio",
    ]

    group_col = None

    for candidate in group_candidates:
        if candidate in df.columns:
            group_col = candidate
            break

    if group_col is None:
        raise ValueError(
            "Could not identify group column "
            "in ols_group_spread_table.csv"
        )

    # Try to identify average return column
    return_candidates = [
        "avg_group_return",
        "mean_group_return",
        "mean_return",
        "avg_return",
        "average_return",
        "mean",
    ]

    return_col = None

    for candidate in return_candidates:
        if candidate in df.columns:
            return_col = candidate
            break

    if return_col is None:

        numeric_cols = [
            col
            for col in df.columns
            if (
                col != group_col
                and pd.api.types.is_numeric_dtype(
                    df[col]
                )
            )
        ]

        if len(
            numeric_cols
        ) == 1:
            return_col = (
                numeric_cols[0]
            )

        else:
            raise ValueError(
                "Could not automatically identify "
                "the average return column.\n"
                f"Available columns: "
                f"{df.columns.tolist()}"
            )

    plot_df = df[
        [
            group_col,
            return_col,
        ]
    ].dropna()

    plot_df = (
        plot_df
        .sort_values(
            group_col
        )
        .reset_index(
            drop=True
        )
    )

    labels = [
        f"G{int(group)}"
        if float(group).is_integer()
        else f"G{group}"
        for group in plot_df[
            group_col
        ]
    ]

    plt.figure(
        figsize=(9, 5)
    )

    plt.bar(
        labels,
        plot_df[
            return_col
        ],
    )

    plt.axhline(
        y=0,
        linewidth=1,
    )

    plt.title(
        "OLS Prediction Decile Returns"
    )

    plt.xlabel(
        "Prediction Decile"
    )

    plt.ylabel(
        "Average 20-Day Forward Return"
    )

    for i, value in enumerate(
        plot_df[
            return_col
        ]
    ):
        plt.text(
            i,
            value,
            f"{value:.2%}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    save_figure(
        "ols_decile_returns.png"
    )


# ============================================================
# Figure 3
# Tree feature reduction comparison
# ============================================================

def plot_tree_feature_reduction() -> None:
    """
    Compare Random Forest and XGBoost
    mean OOS IC across 15, 8, and 5 factors.
    """

    print(
        "\nCreating tree feature reduction chart..."
    )

    reduced_path = (
        TABLES_DIR
        / "reduced_tree_model_comparison.csv"
    )

    if not reduced_path.exists():
        print(
            f"WARNING: Missing file: "
            f"{reduced_path}"
        )
        return

    reduced_df = pd.read_csv(
        reduced_path
    )

    required_cols = {
        "experiment",
        "mean_ic",
    }

    missing = (
        required_cols
        - set(
            reduced_df.columns
        )
    )

    if missing:
        raise ValueError(
            "Reduced-tree comparison is missing "
            f"columns: {missing}"
        )

    # Existing 15-factor clean baselines.
    rf_15_ic = 0.01861
    xgb_15_ic = 0.00910

    rf_8 = reduced_df.loc[
        reduced_df[
            "experiment"
        ] == "rf_8",
        "mean_ic",
    ]

    rf_5 = reduced_df.loc[
        reduced_df[
            "experiment"
        ] == "rf_5",
        "mean_ic",
    ]

    xgb_8 = reduced_df.loc[
        reduced_df[
            "experiment"
        ] == "xgb_8",
        "mean_ic",
    ]

    xgb_5 = reduced_df.loc[
        reduced_df[
            "experiment"
        ] == "xgb_5",
        "mean_ic",
    ]

    if (
        rf_8.empty
        or rf_5.empty
        or xgb_8.empty
        or xgb_5.empty
    ):
        raise ValueError(
            "Could not find all four experiments "
            "rf_8, rf_5, xgb_8, xgb_5."
        )

    feature_counts = [
        15,
        8,
        5,
    ]

    rf_ic = [
        rf_15_ic,
        rf_8.iloc[0],
        rf_5.iloc[0],
    ]

    xgb_ic = [
        xgb_15_ic,
        xgb_8.iloc[0],
        xgb_5.iloc[0],
    ]

    plt.figure(
        figsize=(8, 5)
    )

    plt.plot(
        feature_counts,
        rf_ic,
        marker="o",
        label="Random Forest",
    )

    plt.plot(
        feature_counts,
        xgb_ic,
        marker="o",
        label="XGBoost",
    )

    plt.title(
        "Effect of Feature Reduction on Tree Models"
    )

    plt.xlabel(
        "Number of Factors"
    )

    plt.ylabel(
        "Mean Spearman IC"
    )

    plt.xticks(
        feature_counts
    )

    plt.gca().invert_xaxis()

    plt.legend()

    plt.axhline(
        y=0,
        linewidth=1,
    )

    for x, y in zip(
        feature_counts,
        rf_ic,
    ):
        plt.text(
            x,
            y,
            f"{y:.3f}",
            ha="center",
            va="bottom",
        )

    for x, y in zip(
        feature_counts,
        xgb_ic,
    ):
        plt.text(
            x,
            y,
            f"{y:.3f}",
            ha="center",
            va="top",
        )

    save_figure(
        "tree_feature_reduction.png"
    )


# ============================================================
# Main
# ============================================================

def main() -> None:

    ensure_directories()
    ensure_figure_directory()

    print(
        "=" * 80
    )

    print(
        "GENERATING README FIGURES"
    )

    print(
        "=" * 80
    )

    plot_clean_model_ic_comparison()

    plot_ols_decile_returns()

    plot_tree_feature_reduction()

    print(
        "\n"
        + "=" * 80
    )

    print(
        "README FIGURES FINISHED"
    )

    print(
        "=" * 80
    )

    print(
        "\nFigures saved to:"
    )

    print(
        FIGURES_DIR
    )


if __name__ == "__main__":
    main()