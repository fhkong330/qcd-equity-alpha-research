from __future__ import annotations

from typing import Tuple

import pandas as pd

from src.utils.config import (
    CLEANED_PRICES_FILE,
    MIN_AVG_DOLLAR_VOLUME,
    MIN_HISTORY_DAYS,
    MIN_PRICE,
    RETURNS_FILE,
    TRADABLE_UNIVERSE_FILE,
)
from src.utils.paths import INTERIM_DATA_DIR


def basic_price_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning for OHLCV data.
    """
    required_cols = {
        "date",
        "ticker",
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
    }
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])

    out = out.drop_duplicates(subset=["date", "ticker"])
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Drop rows with missing core fields
    out = out.dropna(subset=["adj_close", "volume"])

    # Remove impossible or unusable values
    out = out[out["adj_close"] > 0]
    out = out[out["volume"] >= 0]

    return out.reset_index(drop=True)


def compute_daily_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily returns from adjusted close.
    """
    out = df[["date", "ticker", "adj_close", "volume"]].copy()
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)

    out["ret_1d"] = out.groupby("ticker")["adj_close"].pct_change()
    out["dollar_volume"] = out["adj_close"] * out["volume"]
    return out


def filter_tradable_universe(
    returns_df: pd.DataFrame,
    min_history_days: int = MIN_HISTORY_DAYS,
    min_price: float = MIN_PRICE,
    min_avg_dollar_volume: float = MIN_AVG_DOLLAR_VOLUME,
) -> pd.DataFrame:
    """
    Filter tickers using simple tradability rules.
    """
    grouped = returns_df.groupby("ticker")

    summary = grouped.agg(
        n_obs=("date", "count"),
        avg_price=("adj_close", "mean"),
        avg_dollar_volume=("dollar_volume", "mean"),
        first_date=("date", "min"),
        last_date=("date", "max"),
    ).reset_index()

    tradable = summary[
        (summary["n_obs"] >= min_history_days)
        & (summary["avg_price"] >= min_price)
        & (summary["avg_dollar_volume"] >= min_avg_dollar_volume)
    ].copy()

    tradable = tradable.sort_values("ticker").reset_index(drop=True)
    return tradable


def apply_universe_filter(
    price_df: pd.DataFrame,
    tradable_universe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Restrict price data to tradable universe.
    """
    tickers = set(tradable_universe["ticker"])
    out = price_df[price_df["ticker"].isin(tickers)].copy()
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)
    return out


def save_interim_outputs(
    cleaned_prices: pd.DataFrame,
    returns_df: pd.DataFrame,
    tradable_universe: pd.DataFrame,
) -> None:
    """
    Save cleaned/interim datasets.
    """
    cleaned_prices.to_parquet(INTERIM_DATA_DIR / CLEANED_PRICES_FILE, index=False)
    returns_df.to_parquet(INTERIM_DATA_DIR / RETURNS_FILE, index=False)
    tradable_universe.to_parquet(INTERIM_DATA_DIR / TRADABLE_UNIVERSE_FILE, index=False)


def run_cleaning_pipeline(raw_price_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Full cleaning pipeline:
    1. Basic cleaning
    2. Compute daily returns and dollar volume
    3. Filter tradable universe
    4. Keep only tradable tickers
    """
    cleaned = basic_price_cleaning(raw_price_df)
    returns_df = compute_daily_returns(cleaned)
    tradable = filter_tradable_universe(returns_df)
    cleaned_filtered = apply_universe_filter(cleaned, tradable)
    returns_filtered = returns_df[returns_df["ticker"].isin(tradable["ticker"])].copy()

    save_interim_outputs(cleaned_filtered, returns_filtered, tradable)
    return cleaned_filtered, returns_filtered, tradable