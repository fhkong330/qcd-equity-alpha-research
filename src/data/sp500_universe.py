from __future__ import annotations

from io import StringIO
from typing import Tuple
import math
import pandas as pd
import requests

from src.utils.config import (
    SP500_CONSTITUENTS_FILE,
    SECTOR_INFO_FILE,
    SP500_WIKI_URL,
    SAMPLED_UNIVERSE_FILE,
)
from src.utils.paths import RAW_DATA_DIR


def _standardize_ticker(symbol: str) -> str:
    """
    Convert Wikipedia tickers to Yahoo Finance format when needed.
    Example: BRK.B -> BRK-B
    """
    return symbol.replace(".", "-").strip().upper()


def fetch_sp500_constituents_from_web() -> pd.DataFrame:
    """
    Download S&P 500 constituents table from Wikipedia.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
    }
    response = requests.get(SP500_WIKI_URL, headers=headers, timeout=30)
    response.raise_for_status()

    tables = pd.read_html(StringIO(response.text))
    if not tables:
        raise ValueError("No tables found on the S&P 500 Wikipedia page.")

    df = tables[0].copy()
    df.columns = [str(col).strip() for col in df.columns]

    required_cols = {"Symbol", "Security", "GICS Sector", "GICS Sub-Industry"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    df["Symbol"] = df["Symbol"].astype(str).map(_standardize_ticker)
    df = df.rename(
        columns={
            "Symbol": "ticker",
            "Security": "security",
            "GICS Sector": "sector",
            "GICS Sub-Industry": "sub_industry",
        }
    )

    df = df[["ticker", "security", "sector", "sub_industry"]].drop_duplicates()
    df = df.sort_values("ticker").reset_index(drop=True)
    return df


def save_sp500_metadata(df: pd.DataFrame) -> None:
    """
    Save full constituents table and sector info table.
    """
    constituents_path = RAW_DATA_DIR / SP500_CONSTITUENTS_FILE
    sector_path = RAW_DATA_DIR / SECTOR_INFO_FILE

    df.to_csv(constituents_path, index=False)

    sector_info = df[["ticker", "sector", "sub_industry"]].copy()
    sector_info.to_csv(sector_path, index=False)


def load_sp500_metadata() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load saved S&P 500 constituents and sector info.
    """
    constituents_path = RAW_DATA_DIR / SP500_CONSTITUENTS_FILE
    sector_path = RAW_DATA_DIR / SECTOR_INFO_FILE

    if not constituents_path.exists() or not sector_path.exists():
        raise FileNotFoundError(
            "S&P 500 metadata files not found. Run fetch_sp500_constituents_from_web() "
            "and save_sp500_metadata() first."
        )

    constituents = pd.read_csv(constituents_path)
    sector_info = pd.read_csv(sector_path)
    return constituents, sector_info


def build_sp500_universe(refresh: bool = True) -> pd.DataFrame:
    """
    Main entry point to fetch and save S&P 500 universe metadata.
    refresh=True，get new data, cover old
    """
    if refresh:
        df = fetch_sp500_constituents_from_web()
        save_sp500_metadata(df)
        return df

    constituents, _ = load_sp500_metadata()
    return constituents

def sample_sp500_universe_by_sector(
    df: pd.DataFrame,
    sample_size: int,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Draw a sector-balanced sample from the S&P 500 universe.

    Logic:
    1. Allocate sample counts to sectors roughly proportional to sector size
    2. Guarantee at least 1 stock per sector (if possible)
    3. Fill remaining slots based on largest fractional remainders
    4. Randomly sample within each sector using a fixed seed
    """
    required_cols = {"ticker", "security", "sector", "sub_industry"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns for sector sampling: {missing_cols}")

    if sample_size <= 0:
        raise ValueError("sample_size must be positive.")

    if sample_size >= len(df):
        return df.copy().sort_values("ticker").reset_index(drop=True)

    df = df.copy()
    sector_counts = (
        df.groupby("sector", dropna=False)
        .size()
        .reset_index(name="sector_n")
        .sort_values("sector")
        .reset_index(drop=True)
    )

    n_sectors = len(sector_counts)
    if sample_size < n_sectors:
        raise ValueError(
            f"sample_size={sample_size} is smaller than number of sectors={n_sectors}. "
            "Increase sample size or use a different sampling rule."
        )

    total_n = sector_counts["sector_n"].sum()

    # proportional target
    sector_counts["raw_alloc"] = sector_counts["sector_n"] / total_n * sample_size

    # at least 1 per sector
    sector_counts["alloc"] = 1

    remaining = sample_size - n_sectors
    if remaining > 0:
        sector_counts["extra_floor"] = (sector_counts["raw_alloc"] - 1).clip(lower=0).apply(math.floor)
        sector_counts["alloc"] += sector_counts["extra_floor"].astype(int)

        used = sector_counts["alloc"].sum()
        leftover = sample_size - used

        if leftover > 0:
            sector_counts["remainder"] = (sector_counts["raw_alloc"] - sector_counts["alloc"]).clip(lower=0)
            sector_counts = sector_counts.sort_values(
                ["remainder", "sector_n"], ascending=[False, False]
            ).reset_index(drop=True)

            for i in range(leftover):
                sector_counts.loc[i, "alloc"] += 1

    # cannot sample more than available in each sector
    sector_counts["alloc"] = sector_counts[["alloc", "sector_n"]].min(axis=1)

    sampled_parts = []
    seed_base = random_state

    for i, row in sector_counts.iterrows():
        sector = row["sector"]
        n_pick = int(row["alloc"])

        sector_df = df[df["sector"] == sector].copy()
        if n_pick <= 0:
            continue

        sampled_sector = sector_df.sample(
            n=n_pick,
            random_state=seed_base + i,
            replace=False,
        )
        sampled_parts.append(sampled_sector)

    sampled_df = pd.concat(sampled_parts, ignore_index=True)

    # If due to capping we ended up short, fill remaining from unsampled names
    shortfall = sample_size - len(sampled_df)
    if shortfall > 0:
        remaining_df = df[~df["ticker"].isin(sampled_df["ticker"])].copy()
        if shortfall > len(remaining_df):
            shortfall = len(remaining_df)

        extra_df = remaining_df.sample(
            n=shortfall,
            random_state=seed_base + 999,
            replace=False,
        )
        sampled_df = pd.concat([sampled_df, extra_df], ignore_index=True)

    sampled_df = sampled_df.drop_duplicates(subset=["ticker"])
    sampled_df = sampled_df.sort_values(["sector", "ticker"]).reset_index(drop=True)

    return sampled_df


def save_sampled_universe(df: pd.DataFrame) -> None:
    """
    Save sampled universe metadata for reproducibility.
    """
    path = RAW_DATA_DIR / SAMPLED_UNIVERSE_FILE
    df.to_csv(path, index=False)



if __name__ == "__main__":
    from src.utils.paths import ensure_directories

    ensure_directories()
    universe_df = build_sp500_universe(refresh=True)
    print(universe_df.head())
    print(f"Saved {len(universe_df)} S&P 500 constituents.")