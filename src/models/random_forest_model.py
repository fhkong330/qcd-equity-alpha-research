from __future__ import annotations

from typing import Iterable

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score


def fit_random_forest_cross_section(
    train_df: pd.DataFrame,
    factor_cols: Iterable[str],
    target_col: str,
    n_estimators: int = 200,
    max_depth: int | None = 5,
    min_samples_leaf: int = 5,
    random_state: int = 42,
) -> dict:
    """
    Fit Random Forest regressor on training data.
    """
    factor_cols = list(factor_cols)
    data = train_df.dropna(subset=factor_cols + [target_col]).copy()
    if data.empty:
        raise ValueError("No valid rows after dropping NaNs for Random Forest.")

    X = data[factor_cols].values
    y = data[target_col].values

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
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
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
        },
    }


def predict_random_forest_cross_section(
    model,
    test_df: pd.DataFrame,
    factor_cols: Iterable[str],
    prediction_col: str = "rf_pred",
) -> pd.DataFrame:
    """
    Predict using fitted Random Forest model.
    """
    factor_cols = list(factor_cols)
    out = test_df.copy()
    X = out[factor_cols].values
    out[prediction_col] = model.predict(X)
    return out


def fit_and_predict_random_forest(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    factor_cols: Iterable[str],
    target_col: str,
    n_estimators: int = 200,
    max_depth: int | None = 5,
    min_samples_leaf: int = 5,
    prediction_col: str = "rf_pred",
) -> dict:
    """
    Fit Random Forest and predict on test set.
    """
    result = fit_random_forest_cross_section(
        train_df=train_df,
        factor_cols=factor_cols,
        target_col=target_col,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
    )
    pred_df = predict_random_forest_cross_section(
        model=result["model"],
        test_df=test_df,
        factor_cols=factor_cols,
        prediction_col=prediction_col,
    )
    result["predictions"] = pred_df
    return result