from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from src.models.elasticnet_model import fit_and_predict_elasticnet
from src.models.lasso_model import fit_and_predict_lasso
from src.models.ols_model import fit_and_predict_ols
from src.models.random_forest_model import fit_and_predict_random_forest
from src.models.ridge_model import fit_and_predict_ridge
from src.models.xgboost_model import fit_and_predict_xgboost


SUPPORTED_MODELS = {
    "ols",
    "ridge",
    "lasso",
    "elasticnet",
    "random_forest",
    "xgboost",
}


def get_rebalance_dates(
    df: pd.DataFrame,
    date_col: str = "date",
    freq: str = "M",
) -> pd.DatetimeIndex:
    """
    Get rebalance dates from available data dates using month-end / week-end style sampling.
    """
    dates = pd.to_datetime(df[date_col]).sort_values().drop_duplicates()
    s = pd.Series(index=dates, data=1)
    rebalance_dates = s.resample(freq).last().dropna().index
    available = pd.DatetimeIndex([dates[dates <= d].max() for d in rebalance_dates if (dates <= d).any()])
    return available.drop_duplicates().sort_values()


def fit_predict_single_window(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    factor_cols: Iterable[str],
    target_col: str,
    model_name: str,
    prediction_col: str,
    model_params: dict | None = None,
) -> dict:
    """
    Dispatch one rolling window fit/predict task to a specific model.
    """
    model_params = model_params or {}
    model_name = model_name.lower()

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model_name: {model_name}")

    if model_name == "ols":
        return fit_and_predict_ols(
            train_df=train_df,
            test_df=test_df,
            factor_cols=factor_cols,
            target_col=target_col,
            prediction_col=prediction_col,
        )

    if model_name == "ridge":
        return fit_and_predict_ridge(
            train_df=train_df,
            test_df=test_df,
            factor_cols=factor_cols,
            target_col=target_col,
            prediction_col=prediction_col,
            **model_params,
        )

    if model_name == "lasso":
        return fit_and_predict_lasso(
            train_df=train_df,
            test_df=test_df,
            factor_cols=factor_cols,
            target_col=target_col,
            prediction_col=prediction_col,
            **model_params,
        )

    if model_name == "elasticnet":
        return fit_and_predict_elasticnet(
            train_df=train_df,
            test_df=test_df,
            factor_cols=factor_cols,
            target_col=target_col,
            prediction_col=prediction_col,
            **model_params,
        )

    if model_name == "random_forest":
        return fit_and_predict_random_forest(
            train_df=train_df,
            test_df=test_df,
            factor_cols=factor_cols,
            target_col=target_col,
            prediction_col=prediction_col,
            **model_params,
        )

    if model_name == "xgboost":
        return fit_and_predict_xgboost(
            train_df=train_df,
            test_df=test_df,
            factor_cols=factor_cols,
            target_col=target_col,
            prediction_col=prediction_col,
            **model_params,
        )

    raise ValueError(f"Unsupported model_name: {model_name}")
    

def rolling_train_predict(
    df: pd.DataFrame,
    factor_cols: Iterable[str],
    target_col: str,
    model_name: str = "ols",
    lookback_window: int = 252,
    rebalance_freq: str = "M",
    min_train_rows: int = 500,
    prediction_col: str | None = None,
    model_params: dict | None = None,
) -> dict:
    """
    Rolling / walk-forward model estimation.

    Logic:
    - sort by date
    - choose rebalance dates
    - for each rebalance date t:
        use data with date in (t - lookback_window, t]
        train on all rows strictly before t
        predict on rows at date t
    """
    factor_cols = list(factor_cols)
    prediction_col = prediction_col or f"{model_name}_pred"
    model_params = model_params or {}

    required_cols = {"date", "ticker", target_col, *factor_cols}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for rolling training: {missing}")

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["date", "ticker"]).reset_index(drop=True)

    rebalance_dates = get_rebalance_dates(data, date_col="date", freq=rebalance_freq)
    #rebalance_dates = rebalance_dates[-3:] #test

    prediction_frames = []
    coefficient_frames = []
    metadata_records = []

    all_dates = pd.Series(sorted(data["date"].drop_duplicates()))

    purge_days = 20

    for reb_date in rebalance_dates:
        prior_dates = all_dates[all_dates < reb_date]

        if len(prior_dates) <= purge_days:
            continue

        eligible_dates = prior_dates.iloc[:-purge_days]

        if eligible_dates.empty:
            continue

        train_dates = eligible_dates.iloc[-lookback_window:]

        print(
            "rebalance:", reb_date,
            "| train_start:", train_dates.iloc[0],
            "| train_end:", train_dates.iloc[-1],
            "| purge_days:", purge_days,
        )

        train_df = data[data["date"].isin(train_dates)].copy()
        test_df = data[data["date"] == reb_date].copy()

        train_df = train_df.dropna(subset=factor_cols + [target_col]).copy()
        test_df = test_df.dropna(subset=factor_cols).copy()

        # ===== Timing audit =====
        audit_date = pd.Timestamp("2024-06-28")

        if reb_date == audit_date:
            print("\n===== TIMING AUDIT =====")
            print("Rebalance date:", reb_date)

            print("\nLast 10 prior dates:")
            print(prior_dates.tail(10).tolist())

            print("\nPurged dates:")
            print(prior_dates.iloc[-purge_days:].tolist())

            print("\nTraining window:")
            print("Train start:", train_dates.iloc[0])
            print("Train end:", train_dates.iloc[-1])
            print("Number of train dates:", len(train_dates))

            print("\nTest date:")
            print(test_df["date"].drop_duplicates().tolist())

            print("========================\n")

        if len(train_df) < min_train_rows or test_df.empty:
            continue

        try:
            result = fit_predict_single_window(
                train_df=train_df,
                test_df=test_df,
                factor_cols=factor_cols,
                target_col=target_col,
                model_name=model_name,
                prediction_col=prediction_col,
                model_params=model_params,
            )
        except Exception as e:
            metadata_records.append(
                {
                    "rebalance_date": reb_date,
                    "model_name": model_name,
                    "status": "failed",
                    "error": str(e),
                    "train_rows": len(train_df),
                    "test_rows": len(test_df),
                }
            )
            continue

        pred_df = result["predictions"].copy()
        pred_df["rebalance_date"] = reb_date
        pred_df["model_name"] = model_name
        prediction_frames.append(pred_df)

        if "coef_df" in result:
            coef_df = result["coef_df"].copy()
            coef_df["rebalance_date"] = reb_date
            coef_df["model_name"] = model_name
            coefficient_frames.append(coef_df)

        elif "importance_df" in result:
            imp_df = result["importance_df"].copy()
            imp_df = imp_df.rename(columns={"importance": "coefficient"})
            imp_df["rebalance_date"] = reb_date
            imp_df["model_name"] = model_name
            coefficient_frames.append(imp_df)

        metadata_records.append(
            {
                "rebalance_date": reb_date,
                "model_name": model_name,
                "status": "success",
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "metric_train_r2": result.get("train_r2"),
                "metric_r2": result.get("r2"),
                "metric_adj_r2": result.get("adj_r2"),
            }
        )

    predictions = (
        pd.concat(prediction_frames, ignore_index=True)
        if prediction_frames
        else pd.DataFrame()
    )
    coefficients = (
        pd.concat(coefficient_frames, ignore_index=True)
        if coefficient_frames
        else pd.DataFrame()
    )
    metadata = pd.DataFrame(metadata_records).sort_values("rebalance_date").reset_index(drop=True)

    return {
        "predictions": predictions,
        "coefficients": coefficients,
        "metadata": metadata,
    }


def run_model_suite(
    df: pd.DataFrame,
    factor_cols: Iterable[str],
    target_col: str,
    model_specs: dict[str, dict],
    lookback_window: int = 252,
    rebalance_freq: str = "M",
    min_train_rows: int = 500,
) -> dict[str, dict]:
    """
    Run multiple models under one unified rolling workflow.

    Example model_specs:
    {
        "ols": {},
        "ridge": {"alpha": 1.0},
        "lasso": {"alpha": 0.001},
        "elasticnet": {"alpha": 0.001, "l1_ratio": 0.5},
        "random_forest": {"n_estimators": 200, "max_depth": 5},
        "xgboost": {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 4}
    }
    """
    results = {}

    for model_name, params in model_specs.items():
        results[model_name] = rolling_train_predict(
            df=df,
            factor_cols=factor_cols,
            target_col=target_col,
            model_name=model_name,
            lookback_window=lookback_window,
            rebalance_freq=rebalance_freq,
            min_train_rows=min_train_rows,
            prediction_col=f"{model_name}_pred",
            model_params=params,
        )

    return results