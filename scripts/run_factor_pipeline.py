from __future__ import annotations

import pandas as pd

from src.data.data_cleaner import run_cleaning_pipeline
from src.data.yahoo_downloader import load_ohlcv_data
from src.factors.momentum import get_momentum_factor_panel
from src.factors.reversal import get_reversal_factor_panel
from src.factors.volatility import get_volatility_factor_panel
from src.factors.technicals import get_technical_factor_panel
from src.preprocessing.normalize import get_factor_columns, normalize_factor_panel
from src.preprocessing.target_builder import add_forward_returns
from src.utils.config import OHLCV_FILE, TARGET_HORIZONS
from src.utils.paths import INTERIM_DATA_DIR, PROCESSED_DATA_DIR, ensure_directories


def merge_factor_panels(panels: list[pd.DataFrame]) -> pd.DataFrame:
    """
    Merge multiple long-format factor panels on [date, ticker].
    """
    if not panels:
        raise ValueError("No factor panels provided.")

    out = panels[0].copy()
    for panel in panels[1:]:
        out = out.merge(panel, on=["date", "ticker"], how="outer")

    out = out.sort_values(["date", "ticker"]).reset_index(drop=True)
    return out


def main() -> None:
    ensure_directories()

    print("Loading raw OHLCV data...")
    raw_df = load_ohlcv_data(filename=OHLCV_FILE)

    print("Running cleaning pipeline...")
    cleaned_prices, returns_df, tradable = run_cleaning_pipeline(raw_df)

    print("Building factor panels...")
    mom_df = get_momentum_factor_panel(cleaned_prices)
    rev_df = get_reversal_factor_panel(cleaned_prices)
    vol_df = get_volatility_factor_panel(cleaned_prices)
    tech_df = get_technical_factor_panel(cleaned_prices)

    factor_df = merge_factor_panels([mom_df, rev_df, vol_df, tech_df])

    factor_cols = get_factor_columns(factor_df)

    # Lag factors by one trading day
    factor_df = factor_df.sort_values(["ticker", "date"]).reset_index(drop=True)

    factor_df[factor_cols] = (
        factor_df.groupby("ticker")[factor_cols]
        .shift(1)
    )

    print("Saving raw factor panel...")
    factor_panel_path = PROCESSED_DATA_DIR / "factor_panels" / "raw_factor_panel.parquet"
    factor_df.to_parquet(factor_panel_path, index=False)

    print("Normalizing factor panel...")
    norm_factor_df = normalize_factor_panel(
        factor_df=factor_df,
        factor_cols=factor_cols,
        method="winsor_zscore",
    )

    normalized_factor_path = PROCESSED_DATA_DIR / "normalized_factors" / "normalized_factor_panel.parquet"
    norm_factor_df.to_parquet(normalized_factor_path, index=False)

    print("Building forward-return targets...")
    target_df = add_forward_returns(
        cleaned_prices[["date", "ticker", "adj_close"]].copy(),
        horizons=TARGET_HORIZONS,
        price_col="adj_close",
    )

    target_path = PROCESSED_DATA_DIR / "targets" / "forward_returns.parquet"
    target_df.to_parquet(target_path, index=False)

    print("Saving cleaned prices for downstream use...")
    cleaned_price_path = INTERIM_DATA_DIR / "cleaned_prices_for_research.parquet"
    cleaned_prices.to_parquet(cleaned_price_path, index=False)

    print("Saving tradable universe...")
    tradable_path = INTERIM_DATA_DIR / "tradable_universe_for_research.parquet"
    tradable.to_parquet(tradable_path, index=False)

    print("Done.")
    print(f"Raw factor panel saved to: {factor_panel_path}")
    print(f"Normalized factor panel saved to: {normalized_factor_path}")
    print(f"Target panel saved to: {target_path}")
    print(f"Number of factor columns: {len(factor_cols)}")
    print(f"Number of tradable tickers: {tradable['ticker'].nunique()}")


if __name__ == "__main__":
    main()