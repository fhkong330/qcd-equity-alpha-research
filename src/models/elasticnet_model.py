from __future__ import annotations

from typing import Iterable

import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.metrics import r2_score


def fit_elasticnet_cross_section(
    train_df: pd.DataFrame,
    factor_cols: Iterable[str],
    target_col: str,
    alpha: float = 0.001,
    l1_ratio: float = 0.5,
    max_iter: int = 10000,
) -> dict:
    """
    Fit Elastic Net regression on training data.
    """
    factor_cols = list(factor_cols)
    data = train_df.dropna(subset=factor_cols + [target_col]).copy()
    if data.empty:
        raise ValueError("No valid rows after dropping NaNs for ElasticNet.")

    X = data[factor_cols].values
    y = data[target_col].values

    model = ElasticNet(
        alpha=alpha,
        l1_ratio=l1_ratio,
        max_iter=max_iter,
        random_state=42,
    )
    model.fit(X, y)

    y_hat = model.predict(X)
    train_r2 = r2_score(y, y_hat)

    coef_df = pd.DataFrame(
        {
            "factor": factor_cols,
            "coefficient": model.coef_,
        }
    )
    coef_df["selected"] = coef_df["coefficient"] != 0

    return {
        "model": model,
        "coef_df": coef_df,
        "intercept": float(model.intercept_),
        "train_r2": train_r2,
        "n_obs": len(data),
        "alpha": alpha,
        "l1_ratio": l1_ratio,
    }


def predict_elasticnet_cross_section(
    model,
    test_df: pd.DataFrame,
    factor_cols: Iterable[str],
    prediction_col: str = "elasticnet_pred",
) -> pd.DataFrame:
    """
    Predict using fitted Elastic Net model.
    """
    factor_cols = list(factor_cols)
    out = test_df.copy()
    X = out[factor_cols].values
    out[prediction_col] = model.predict(X)
    return out


def fit_and_predict_elasticnet(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    factor_cols: Iterable[str],
    target_col: str,
    alpha: float = 0.001,
    l1_ratio: float = 0.5,
    prediction_col: str = "elasticnet_pred",
) -> dict:
    """
    Fit Elastic Net and predict on test set.
    """
    result = fit_elasticnet_cross_section(
        train_df=train_df,
        factor_cols=factor_cols,
        target_col=target_col,
        alpha=alpha,
        l1_ratio=l1_ratio,
    )
    pred_df = predict_elasticnet_cross_section(
        model=result["model"],
        test_df=test_df,
        factor_cols=factor_cols,
        prediction_col=prediction_col,
    )
    result["predictions"] = pred_df
    return result