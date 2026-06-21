from __future__ import annotations

import time
from typing import Iterable, Optional

import pandas as pd
import requests

from src.utils.config import (
    BENCHMARK_FILE,
    BENCHMARK_TICKER,
    END_DATE,
    OHLCV_FILE,
    POLYGON_API_KEY,
    POLYGON_BASE_URL,
    START_DATE,
)
from src.utils.paths import RAW_DATA_DIR


def _normalize_ohlcv_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize OHLCV column names and basic types.
    """
    df = df.copy()
    df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]

    expected_cols = {"date", "ticker", "open", "high", "low", "close", "volume"}
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing expected OHLCV columns: {missing_cols}")

    if "adj_close" not in df.columns:
        df["adj_close"] = df["close"]

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    numeric_cols = ["open", "high", "low", "close", "adj_close", "volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["date", "ticker"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    return df[
        ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    ]


def _download_single_ticker(
    ticker: str,
    start_date: str,
    end_date: str,
    auto_adjust: bool,
) -> pd.DataFrame:
    """
    Download daily OHLCV data for a single ticker from Polygon aggregates API.
    """
    if not POLYGON_API_KEY:
        raise ValueError(
            "POLYGON_API_KEY is empty. Please set it in your environment first."
        )

    url = (
        f"{POLYGON_BASE_URL}/v2/aggs/ticker/{ticker}/range/1/day/"
        f"{start_date}/{end_date}"
    )

    params = {
        "adjusted": "true" if auto_adjust else "false",
        "sort": "asc",
        "limit": 50000,
        "apiKey": POLYGON_API_KEY,
    }

    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
    except Exception as e:
        print(f"{ticker} failed: {e}")
        return pd.DataFrame()

    results = payload.get("results", [])
    if not results:
        print(f"{ticker} returned empty data")
        return pd.DataFrame()

    df = pd.DataFrame(results)

    rename_map = {
        "t": "date",
        "o": "open",
        "h": "high",
        "l": "low",
        "c": "close",
        "v": "volume",
    }
    df = df.rename(columns=rename_map)

    df["date"] = (
        pd.to_datetime(df["date"], unit="ms", utc=True)
        .dt.tz_convert("America/New_York")
        .dt.tz_localize(None)
        .dt.normalize()
    )

    df["ticker"] = ticker

    # Keep downstream schema unchanged
    df["adj_close"] = df["close"]

    return _normalize_ohlcv_columns(df)


def save_ohlcv_data(df: pd.DataFrame, filename: str = OHLCV_FILE) -> None:
    """
    Save OHLCV data to parquet.
    """
    path = RAW_DATA_DIR / filename
    df.to_parquet(path, index=False)


def load_ohlcv_data(filename: str = OHLCV_FILE) -> pd.DataFrame:
    """
    Load OHLCV data from parquet.
    """
    path = RAW_DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"OHLCV file not found: {path}")
    return pd.read_parquet(path)


def save_benchmark_data(df: pd.DataFrame, filename: str = BENCHMARK_FILE) -> None:
    """
    Save benchmark data to parquet.
    """
    path = RAW_DATA_DIR / filename
    df.to_parquet(path, index=False)


def download_ohlcv_data(
    tickers: Iterable[str],
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    auto_adjust: bool = True,
    pause_seconds: float = 0.2,
    incremental_save: bool = True,
    filename: str = OHLCV_FILE,
) -> pd.DataFrame:
    """
    Download daily OHLCV data sequentially ticker by ticker from Polygon.

    Returns a long-format DataFrame:
        date, ticker, open, high, low, close, adj_close, volume
    """
    tickers = list(dict.fromkeys(tickers))
    if not tickers:
        raise ValueError("Ticker list is empty.")

    path = RAW_DATA_DIR / filename

    existing_df = pd.DataFrame()
    downloaded_tickers: set[str] = set()

    if incremental_save and path.exists():
        existing_df = pd.read_parquet(path)
        if not existing_df.empty and "ticker" in existing_df.columns:
            existing_df["ticker"] = existing_df["ticker"].astype(str)
            downloaded_tickers = set(existing_df["ticker"].unique())

    remaining_tickers = [t for t in tickers if t not in downloaded_tickers]

    print(f"Total requested tickers: {len(tickers)}")
    print(f"Already downloaded tickers: {len(downloaded_tickers)}")
    print(f"Remaining tickers to download: {len(remaining_tickers)}")

    if not remaining_tickers:
        print("All requested tickers are already available locally.")
        if existing_df.empty:
            raise ValueError("Local OHLCV file exists but contains no data.")
        return _normalize_ohlcv_columns(existing_df)

    print(f"Start Polygon sequential downloading for {len(remaining_tickers)} tickers...")

    for i, ticker in enumerate(remaining_tickers, start=1):
        print(f"\n[{i}/{len(remaining_tickers)}] Downloading {ticker}...")

        df_ticker = _download_single_ticker(
            ticker=ticker,
            start_date=start_date,
            end_date=end_date,
            auto_adjust=auto_adjust,
        )

        if df_ticker.empty:
            time.sleep(pause_seconds)
            continue

        if incremental_save and path.exists():
            current_df = pd.read_parquet(path)
            combined_df = pd.concat([current_df, df_ticker], ignore_index=True)
        else:
            combined_df = df_ticker.copy()

        combined_df = combined_df.drop_duplicates(
            subset=["date", "ticker"], keep="last"
        )
        combined_df = combined_df.sort_values(["ticker", "date"]).reset_index(drop=True)

        if incremental_save:
            combined_df.to_parquet(path, index=False)
            print(
                f"{ticker} saved. Total tickers so far: "
                f"{combined_df['ticker'].nunique()}"
            )

        time.sleep(pause_seconds)

    if incremental_save:
        if not path.exists():
            raise ValueError("No data downloaded.")
        final_df = pd.read_parquet(path)
    else:
        raise ValueError("incremental_save=False is not supported in this mode.")

    final_df = _normalize_ohlcv_columns(final_df)

    print("\nDownload summary:")
    print(f"Final ticker count: {final_df['ticker'].nunique()}")
    print(f"Final row count: {len(final_df):,}")

    return final_df


def download_benchmark_data(
    ticker: str = BENCHMARK_TICKER,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """
    Download benchmark price data (default SPY) from Polygon.
    """
    df = _download_single_ticker(
        ticker=ticker,
        start_date=start_date,
        end_date=end_date,
        auto_adjust=auto_adjust,
    )

    if df.empty:
        raise ValueError(f"Benchmark download failed for ticker: {ticker}")

    return df


def run_full_download(
    tickers: Iterable[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> None:
    """
    Download and save stock OHLCV + benchmark OHLCV.
    """
    start_date = start_date or START_DATE
    end_date = end_date or END_DATE

    stock_df = download_ohlcv_data(
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        auto_adjust=True,
        pause_seconds=0.2,
        incremental_save=True,
        filename=OHLCV_FILE,
    )

    benchmark_df = download_benchmark_data(
        ticker=BENCHMARK_TICKER,
        start_date=start_date,
        end_date=end_date,
        auto_adjust=True,
    )
    save_benchmark_data(benchmark_df)

    print(f"\nSaved stock OHLCV to {RAW_DATA_DIR / OHLCV_FILE}")
    print(f"Saved benchmark OHLCV to {RAW_DATA_DIR / BENCHMARK_FILE}")
    print(f"Stock rows: {len(stock_df):,}")
    print(f"Stock tickers: {stock_df['ticker'].nunique()}")
    print(f"Benchmark rows: {len(benchmark_df):,}")