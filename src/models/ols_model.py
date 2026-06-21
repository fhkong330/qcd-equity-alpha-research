from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm


def fit_ols_cross_section(
    train_df: pd.DataFrame,
    factor_cols: Iterable[str],
    target_col: str,
) -> dict:
    """
    Fit OLS on a training cross-section or stacked training sample.
    """
    factor_cols = list(factor_cols)
    required = set(factor_cols + [target_col])
    missing = required - set(train_df.columns)
    if missing:
        raise ValueError(f"Missing columns for OLS: {missing}")

    data = train_df.dropna(subset=factor_cols + [target_col]).copy()
    if data.empty:
        raise ValueError("No valid rows after dropping NaNs for OLS.")

    X = data[factor_cols]
    y = data[target_col]

    X_const = sm.add_constant(X, has_constant="add")
    model = sm.OLS(y, X_const).fit()

    coef = model.params.reindex(["const"] + factor_cols)
    coef_df = coef.reset_index()
    coef_df.columns = ["factor", "coefficient"]

    tvalues = model.tvalues.reindex(["const"] + factor_cols)
    pvalues = model.pvalues.reindex(["const"] + factor_cols)

    stats_df = pd.DataFrame(
        {
            "factor": ["const"] + factor_cols,
            "coefficient": coef.values,
            "t_value": tvalues.values,
            "p_value": pvalues.values,
        }
    )

    return {
        "model": model,
        "coef_df": coef_df,
        "stats_df": stats_df,
        "r2": model.rsquared,
        "adj_r2": model.rsquared_adj,
        "aic": model.aic,
        "bic": model.bic,
        "n_obs": int(model.nobs),
    }


def predict_ols_cross_section(
    model,
    test_df: pd.DataFrame,
    factor_cols: Iterable[str],
    prediction_col: str = "ols_pred",
) -> pd.DataFrame:
    """
    Predict using a fitted statsmodels OLS object.
    """
    factor_cols = list(factor_cols)
    missing = set(factor_cols) - set(test_df.columns)
    if missing:
        raise ValueError(f"Missing columns for OLS prediction: {missing}")

    out = test_df.copy()
    X = out[factor_cols]
    X_const = sm.add_constant(X, has_constant="add")
    out[prediction_col] = model.predict(X_const)
    return out


def fit_and_predict_ols(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    factor_cols: Iterable[str],
    target_col: str,
    prediction_col: str = "ols_pred",
) -> dict:
    """
    Convenience wrapper for fitting OLS and predicting on a test set.
    """
    result = fit_ols_cross_section(train_df, factor_cols, target_col)
    pred_df = predict_ols_cross_section(
        model=result["model"],
        test_df=test_df,
        factor_cols=factor_cols,
        prediction_col=prediction_col,
    )
    result["predictions"] = pred_df
    return result