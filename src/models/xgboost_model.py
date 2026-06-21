from __future__ import annotations

from typing import Iterable

import pandas as pd
from sklearn.metrics import r2_score
from xgboost import XGBRegressor


def fit_xgboost_cross_section(
    train_df: pd.DataFrame,
    factor_cols: Iterable[str],
    target_col: str,
    n_estimators: int = 300,
    learning_rate: float = 0.05,
    max_depth: int = 4,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    random_state: int = 42,
) -> dict:
    """
    Fit XGBoost regressor on training data.
    """
    factor_cols = list(factor_cols)
    data = train_df.dropna(subset=factor_cols + [target_col]).copy()
    if data.empty:
        raise ValueError("No valid rows after dropping NaNs for XGBoost.")

    X = data[factor_cols].values
    y = data[target_col].values

    model = XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        objective="reg:squarederror",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X, y)

    y_hat = model.predict(X)
    train_r2 = r2_score(y, y_hat)

    importance_df = pd.DataFrame(
        {
            "factor": factor_cols,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False).reset_index(drop=True)

    return {
        "model": model,
        "importance_df": importance_df,
        "train_r2": train_r2,
        "n_obs": len(data),
        "params": {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
        },
    }


def predict_xgboost_cross_section(
    model,
    test_df: pd.DataFrame,
    factor_cols: Iterable[str],
    prediction_col: str = "xgb_pred",
) -> pd.DataFrame:
    """
    Predict using fitted XGBoost model.
    """
    factor_cols = list(factor_cols)
    out = test_df.copy()
    X = out[factor_cols].values
    out[prediction_col] = model.predict(X)
    return out


def fit_and_predict_xgboost(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    factor_cols: Iterable[str],
    target_col: str,
    n_estimators: int = 300,
    learning_rate: float = 0.05,
    max_depth: int = 4,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    prediction_col: str = "xgb_pred",
) -> dict:
    """
    Fit XGBoost and predict on test set.
    """
    result = fit_xgboost_cross_section(
        train_df=train_df,
        factor_cols=factor_cols,
        target_col=target_col,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
    )
    pred_df = predict_xgboost_cross_section(
        model=result["model"],
        test_df=test_df,
        factor_cols=factor_cols,
        prediction_col=prediction_col,
    )
    result["predictions"] = pred_df
    return result