treasure_qcd_project/
│
├── README.md
├── requirements.txt
├── config/
│   ├── settings.yaml
│   ├── universe_config.yaml
│   ├── factor_config.yaml
│   └── model_config.yaml
│
├── data/
│   ├── raw/
│   │   ├── sp500_constituents.csv
│   │   ├── sector_info.csv
│   │   ├── ohlcv_daily.parquet
│   │   └── benchmark_prices.parquet
│   │
│   ├── interim/
│   │   ├── cleaned_prices.parquet
│   │   ├── returns.parquet
│   │   └── tradable_universe.parquet
│   │
│   └── processed/
│       ├── factor_panels/
│       ├── normalized_factors/
│       ├── targets/
│       ├── model_inputs/
│       └── signals/
│
├── notebooks/
│   ├── 01_data_download.ipynb
│   ├── 02_factor_research.ipynb
│   ├── 03_single_factor_evaluation.ipynb
│   ├── 04_cross_sectional_models.ipynb
│   ├── 05_regularized_models.ipynb
│   ├── 06_tree_models.ipynb
│   ├── 07_backtest_and_portfolio.ipynb
│   └── 08_final_report.ipynb
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── sp500_universe.py
│   │   ├── yahoo_downloader.py
│   │   ├── cache_manager.py
│   │   ├── data_cleaner.py
│   │   └── benchmark_loader.py
│   │
│   ├── factors/
│   │   ├── __init__.py
│   │   ├── base_factor.py
│   │   ├── momentum.py
│   │   ├── reversal.py
│   │   ├── volatility.py
│   │   ├── liquidity.py
│   │   ├── technicals.py
│   │   ├── alpha_library.py
│   │   └── factor_registry.py
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── winsorize.py
│   │   ├── normalize.py
│   │   ├── rank_transform.py
│   │   └── target_builder.py
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── ic_metrics.py
│   │   ├── decay_analysis.py
│   │   ├── turnover.py
│   │   ├── serial_corr.py
│   │   ├── regression_diagnostics.py
│   │   └── performance_summary.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── equal_weight.py
│   │   ├── ols_model.py
│   │   ├── ridge_model.py
│   │   ├── lasso_model.py
│   │   ├── elasticnet_model.py
│   │   ├── random_forest_model.py
│   │   ├── xgboost_model.py
│   │   ├── rolling_trainer.py
│   │   └── model_registry.py
│   │
│   ├── portfolio/
│   │   ├── __init__.py
│   │   ├── signal_builder.py
│   │   ├── grouping.py
│   │   ├── backtest_engine.py
│   │   ├── sector_neutral.py
│   │   ├── transaction_cost.py
│   │   └── portfolio_metrics.py
│   │
│   ├── reporting/
│   │   ├── __init__.py
│   │   ├── tables.py
│   │   ├── charts.py
│   │   ├── model_report.py
│   │   └── export_results.py
│   │
│   └── utils/
│       ├── __init__.py
│       ├── paths.py
│       ├── logger.py
│       ├── dates.py
│       └── helpers.py
│
├── outputs/
│   ├── figures/
│   ├── tables/
│   ├── diagnostics/
│   ├── backtests/
│   └── reports/
│
├── scripts/
│   ├── run_download.py
│   ├── run_factor_pipeline.py
│   ├── run_single_factor_eval.py
│   ├── run_ols_pipeline.py
│   ├── run_regularized_pipeline.py
│   ├── run_tree_pipeline.py
│   ├── run_backtest.py
│   └── run_full_research.py
│
└── tests/
    ├── test_factors.py
    ├── test_targets.py
    ├── test_models.py
    └── test_backtest.py


    $env:POLYGON_API_KEY="K5Xd4uXjKCwbC9JTkb3k9xUZlZOlCgJi"