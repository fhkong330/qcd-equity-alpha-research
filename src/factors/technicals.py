from __future__ import annotations

import numpy as np
import pandas as pd


def add_technical_factors(price_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute price-volume technical factors.

    Factors:
    - roc_10: 10-day rate of change
    - vroc_10: 10-day volume rate of change
    - obv: on-balance volume
    - obv_z_20: 20-day z-score of OBV
    - pvt: price-volume trend
    - pvt_z_20: 20-day z-score of PVT
    - rsi_14: relative strength index
    - bollinger_pos_20: price position within Bollinger band
    """
    df = price_df.copy()
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    g_close = df.groupby("ticker")["adj_close"]
    g_volume = df.groupby("ticker")["volume"]

    ret_1d = g_close.pct_change()

    df["roc_10"] = g_close.pct_change(10)
    df["vroc_10"] = g_volume.pct_change(10)

    signed_volume = np.sign(ret_1d.fillna(0.0)) * df["volume"]
    df["obv"] = signed_volume.groupby(df["ticker"]).cumsum()

    df["pvt"] = (ret_1d.fillna(0.0) * df["volume"]).groupby(df["ticker"]).cumsum()

    # Rolling z-score helper
    def rolling_zscore(series: pd.Series, window: int, min_periods: int) -> pd.Series:
        rolling_mean = series.rolling(window=window, min_periods=min_periods).mean()
        rolling_std = series.rolling(window=window, min_periods=min_periods).std()
        z = (series - rolling_mean) / rolling_std
        return z

    df["obv_z_20"] = (
        df.groupby("ticker")["obv"]
        .apply(lambda x: rolling_zscore(x, window=20, min_periods=15))
        .reset_index(level=0, drop=True)
    )

    df["pvt_z_20"] = (
        df.groupby("ticker")["pvt"]
        .apply(lambda x: rolling_zscore(x, window=20, min_periods=15))
        .reset_index(level=0, drop=True)
    )

    # RSI(14)
    delta = g_close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = (
        gain.groupby(df["ticker"])
        .rolling(window=14, min_periods=10)
        .mean()
        .reset_index(level=0, drop=True)
    )
    avg_loss = (
        loss.groupby(df["ticker"])
        .rolling(window=14, min_periods=10)
        .mean()
        .reset_index(level=0, drop=True)
    )

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # Bollinger band position
    ma_20 = (
        g_close.rolling(window=20, min_periods=15)
        .mean()
        .reset_index(level=0, drop=True)
    )
    std_20 = (
        g_close.rolling(window=20, min_periods=15)
        .std()
        .reset_index(level=0, drop=True)
    )

    upper_band = ma_20 + 2 * std_20
    lower_band = ma_20 - 2 * std_20
    band_width = upper_band - lower_band

    df["bollinger_pos_20"] = (df["adj_close"] - lower_band) / band_width.replace(0, np.nan)

    return df


def get_technical_factor_panel(price_df: pd.DataFrame) -> pd.DataFrame:
    """
    Return long-format technical factor panel.
    """
    df = add_technical_factors(price_df)
    factor_cols = [
        "roc_10",
        "vroc_10",
        "obv_z_20",
        "pvt_z_20",
        "rsi_14",
        "bollinger_pos_20",
    ]
    return df[["date", "ticker"] + factor_cols].copy()