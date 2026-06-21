from __future__ import annotations

import numpy as np
import pandas as pd


def annualized_return(returns: pd.Series, periods_per_year: int = 12) -> float:
    """
    Annualized return from periodic return series.
    """
    r = returns.dropna()
    if len(r) == 0:
        return np.nan

    cumulative = (1.0 + r).prod()
    n_periods = len(r)
    return cumulative ** (periods_per_year / n_periods) - 1.0


def annualized_volatility(returns: pd.Series, periods_per_year: int = 12) -> float:
    """
    Annualized volatility.
    """
    r = returns.dropna()
    if len(r) < 2:
        return np.nan
    return r.std() * np.sqrt(periods_per_year)


def sharpe_ratio(
    returns: pd.Series,
    periods_per_year: int = 12,
    risk_free_rate: float = 0.0,
) -> float:
    """
    Simple annualized Sharpe ratio.
    """
    r = returns.dropna()
    if len(r) < 2:
        return np.nan

    rf_per_period = risk_free_rate / periods_per_year
    excess = r - rf_per_period
    vol = excess.std()
    if pd.isna(vol) or vol == 0:
        return np.nan

    return excess.mean() / vol * np.sqrt(periods_per_year)


def max_drawdown(returns: pd.Series) -> float:
    """
    Max drawdown from return series.
    """
    r = returns.dropna()
    if len(r) == 0:
        return np.nan

    wealth = (1.0 + r).cumprod()
    peak = wealth.cummax()
    drawdown = wealth / peak - 1.0
    return drawdown.min()


def win_rate(returns: pd.Series) -> float:
    """
    Fraction of periods with positive return.
    """
    r = returns.dropna()
    if len(r) == 0:
        return np.nan
    return (r > 0).mean()


def summarize_return_series(
    returns_df: pd.DataFrame,
    return_col: str,
    periods_per_year: int = 12,
    risk_free_rate: float = 0.0,
    label: str | None = None,
) -> pd.DataFrame:
    """
    Summarize one return series into a one-row DataFrame.
    """
    if return_col not in returns_df.columns:
        raise ValueError(f"Missing return column: {return_col}")

    r = returns_df[return_col].dropna()

    summary = pd.DataFrame(
        [
            {
                "label": label or return_col,
                "n_periods": len(r),
                "avg_period_return": r.mean() if len(r) > 0 else np.nan,
                "std_period_return": r.std() if len(r) > 1 else np.nan,
                "annualized_return": annualized_return(r, periods_per_year=periods_per_year),
                "annualized_volatility": annualized_volatility(r, periods_per_year=periods_per_year),
                "sharpe_ratio": sharpe_ratio(
                    r,
                    periods_per_year=periods_per_year,
                    risk_free_rate=risk_free_rate,
                ),
                "max_drawdown": max_drawdown(r),
                "win_rate": win_rate(r),
            }
        ]
    )

    return summary


def summarize_backtest_dict(
    backtest_result: dict,
    periods_per_year: int = 12,
    risk_free_rate: float = 0.0,
) -> pd.DataFrame:
    """
    Summarize standard outputs from build_group_backtest_panel().
    """
    summaries = []

    if "long_short_returns" in backtest_result:
        df = backtest_result["long_short_returns"]
        if "long_short_return" in df.columns:
            summaries.append(
                summarize_return_series(
                    df,
                    return_col="long_short_return",
                    periods_per_year=periods_per_year,
                    risk_free_rate=risk_free_rate,
                    label="long_short",
                )
            )

    if "top_group_returns" in backtest_result:
        df = backtest_result["top_group_returns"]
        if "top_group_return" in df.columns:
            summaries.append(
                summarize_return_series(
                    df,
                    return_col="top_group_return",
                    periods_per_year=periods_per_year,
                    risk_free_rate=risk_free_rate,
                    label="top_group",
                )
            )

    if "bottom_group_returns" in backtest_result:
        df = backtest_result["bottom_group_returns"]
        if "bottom_group_return" in df.columns:
            summaries.append(
                summarize_return_series(
                    df,
                    return_col="bottom_group_return",
                    periods_per_year=periods_per_year,
                    risk_free_rate=risk_free_rate,
                    label="bottom_group",
                )
            )

    if not summaries:
        return pd.DataFrame()

    return pd.concat(summaries, ignore_index=True)