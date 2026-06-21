from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score


def fit_ridge_cross_section(
    train_df: pd.DataFrame,
    factor_cols: Iterable[str],
    target_col: str,
    alpha: float = 1.0,
) -> dict:
    """
    Fit Ridge regression on training data.
    """
    factor_cols = list(factor_cols)
    data = train_df.dropna(subset=factor_cols + [target_col]).copy()
    if data.empty:
        raise ValueError("No valid rows after dropping NaNs for Ridge.")

    X = data[factor_cols].values
    y = data[target_col].values

    model = Ridge(alpha=alpha, random_state=None)
    model.fit(X, y)

    y_hat = model.predict(X)
    train_r2 = r2_score(y, y_hat)

    coef_df = pd.DataFrame(
        {
            "factor": factor_cols,
            "coefficient": model.coef_,
        }
    )

    return {
        "model": model,
        "coef_df": coef_df,
        "intercept": float(model.intercept_),
        "train_r2": train_r2,
        "n_obs": len(data),
        "alpha": alpha,
    }


def predict_ridge_cross_section(
    model,
    test_df: pd.DataFrame,
    factor_cols: Iterable[str],
    prediction_col: str = "ridge_pred",
) -> pd.DataFrame:
    """
    Predict using fitted Ridge model.
    """
    factor_cols = list(factor_cols)
    out = test_df.copy()
    X = out[factor_cols].values
    out[prediction_col] = model.predict(X)
    return out


def fit_and_predict_ridge(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    factor_cols: Iterable[str],
    target_col: str,
    alpha: float = 1.0,
    prediction_col: str = "ridge_pred",
) -> dict:
    """
    Fit Ridge and predict on test set.
    """
    result = fit_ridge_cross_section(
        train_df=train_df,
        factor_cols=factor_cols,
        target_col=target_col,
        alpha=alpha,
    )
    pred_df = predict_ridge_cross_section(
        model=result["model"],
        test_df=test_df,
        factor_cols=factor_cols,
        prediction_col=prediction_col,
    )
    result["predictions"] = pred_df
    return result