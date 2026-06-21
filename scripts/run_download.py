from src.data.sp500_universe import (
    build_sp500_universe,
    sample_sp500_universe_by_sector,
    save_sampled_universe,
)
from src.data.yahoo_downloader import run_full_download
from src.utils.config import (
    USE_SAMPLED_UNIVERSE,
    SAMPLED_UNIVERSE_SIZE,
    SAMPLED_UNIVERSE_RANDOM_STATE,
)
from src.utils.paths import ensure_directories


# def main() -> None:
#     ensure_directories()

#     universe_df = build_sp500_universe(refresh=True)
#     tickers = universe_df["ticker"].tolist()

#     print(f"Downloaded universe metadata for {len(tickers)} tickers.")
#     run_full_download(tickers=tickers)

def main() -> None:
    ensure_directories()

    universe_df = build_sp500_universe(refresh=True)
    print(f"Downloaded universe metadata for {len(universe_df)} tickers.")

    if USE_SAMPLED_UNIVERSE:
        universe_df = sample_sp500_universe_by_sector(
            df=universe_df,
            sample_size=SAMPLED_UNIVERSE_SIZE,
            random_state=SAMPLED_UNIVERSE_RANDOM_STATE,
        )
        save_sampled_universe(universe_df)
        print(
            f"Using sector-balanced sampled universe: "
            f"{len(universe_df)} tickers "
            f"(random_state={SAMPLED_UNIVERSE_RANDOM_STATE})"
        )

    tickers = universe_df["ticker"].tolist()
    run_full_download(tickers=tickers)


if __name__ == "__main__":
    main()