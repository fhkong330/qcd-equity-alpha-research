# Cross-Sectional Equity Factor Research

## Overview

This project develops an end-to-end cross-sectional equity research pipeline for predicting future stock returns using price- and volume-derived factors.

The workflow covers:

- OHLCV data cleaning and universe construction
- Factor engineering and cross-sectional normalization
- Standalone factor evaluation
- Purged walk-forward model training
- Linear and nonlinear model comparison
- Decile portfolio backtesting
- Factor attribution and ablation
- Reduced-feature robustness analysis

A central focus of the project is **point-in-time validation**. A timing audit during development identified forward-label overlap in the original walk-forward procedure. The final framework therefore applies a **20-trading-day label purge** and a **one-day predictor lag**.

Under the corrected framework, simple linear models generalized better than Random Forest and XGBoost. Reducing weak and redundant predictors substantially improved the nonlinear models, but they still did not consistently outperform OLS.

---

## Key Results

### Clean Out-of-Sample Model Comparison

| Model | Features | Mean OOS IC | ICIR | IC t-stat | Hit Ratio |
|---|---:|---:|---:|---:|---:|
| **OLS** | 15 | **0.0381** | **0.167** | **0.784** | **54.5%** |
| Ridge | 15 | 0.0381 | 0.167 | 0.784 | 54.5% |
| Elastic Net | 15 | 0.0375 | 0.163 | 0.763 | 54.5% |
| Lasso | 15 | 0.0373 | 0.162 | 0.760 | 54.5% |
| Random Forest | 15 | 0.0186 | 0.106 | 0.495 | 54.5% |
| XGBoost | 15 | 0.0091 | 0.060 | 0.282 | 45.5% |

<p align="center">
  <img src="outputs/figures/clean_model_ic_comparison.png" width="800">
</p>

The 15-factor OLS model achieved the strongest clean ranking performance:

- **Mean OOS IC:** 0.0381
- **Long-short average period return:** 2.83%
- **Annualized long-short return:** 36.5%
- **Long-short Sharpe:** 1.49
- **Maximum drawdown:** -14.6%
- **Long-short win rate:** 59.1%

Given the limited number of clean out-of-sample rebalance periods, portfolio statistics are treated primarily as research diagnostics rather than estimates of achievable live performance.

---

# Research Setup

## Data

The project uses approximately 10 years of daily U.S. equity OHLCV data.

After cleaning and universe construction, the research dataset contains approximately:

- **496 stocks**
- **366,000+ stock-date observations**
- Daily OHLCV observations
- Monthly portfolio rebalancing

Key configuration parameters include:

```python
REBALANCE_FREQ = "M"
LOOKBACK_WINDOW = 252
MIN_HISTORY = 252
MIN_PRICE = 5
MIN_AVG_DV = 1_000_000
TARGET_HORIZONS = [5, 10, 20]
```

The main prediction target is the 20-trading-day forward return:

\[
R_{i,t}^{20D}
=
\frac{P_{i,t+20}}{P_{i,t}} - 1
\]

---

## Factor Universe

The final model uses 15 price- and volume-derived factors.

### Momentum
- `mom_12m_1m`
- `mom_6m_1m`
- `mom_3m_1m`

### Reversal
- `rev_1d`
- `rev_5d`
- `rev_21d`

### Volatility / Risk
- `vol_20d`
- `vol_60d`
- `atr_14`

### Technical / Price-Volume
- `roc_10`
- `vroc_10`
- `obv_z_20`
- `pvt_z_20`
- `rsi_14`
- `bollinger_pos_20`

Factors are processed cross-sectionally using winsorization and standardization before model training.

---

# Point-in-Time Validation

## Rolling Walk-Forward Framework

Models are trained using a rolling historical window and generate predictions at monthly rebalance dates.

At each rebalance:

1. Construct the eligible historical training sample.
2. Remove observations whose forward-return labels are not yet fully realized.
3. Train the model using the historical cross-sectional panel.
4. Predict the current stock cross-section.
5. Rank stocks using model predictions.
6. Evaluate subsequent realized returns.

A new model is estimated at every rebalance date.

---

## 20-Day Label Purge

A timing audit identified forward-label overlap in the initial walk-forward implementation.

Because the target is:

\[
R_t^{20D}
=
\frac{P_{t+20}}{P_t}-1
\]

training observations close to the rebalance date may contain labels that would not yet have been known at prediction time.

The final framework therefore excludes the most recent 20 trading dates from the eligible training sample before each rebalance.

This ensures that all training labels are fully realized before the prediction date.

---

## One-Day Predictor Lag

Some technical predictors calculated at date \(t\) use the closing price or other end-of-day information from that date.

To enforce a conservative timing convention, all predictors are lagged by one trading day:

\[
X_t \leftarrow X_{t-1}
\]

Therefore, predictors used for date \(t\) contain only information available through \(t-1\).

The final validation framework combines:

- **20-day label purge**
- **1-day predictor lag**
- **252-day rolling training window**
- **Monthly out-of-sample prediction**

---

# Models

The project compares six model specifications:

### Linear Models
- Ordinary Least Squares
- Ridge
- Lasso
- Elastic Net

### Nonlinear Models
- Random Forest
- XGBoost

OLS serves as the primary transparent benchmark.

Random Forest and XGBoost test whether nonlinear thresholds and factor interactions provide additional predictive information.

Baseline Random Forest configuration:

```python
RandomForestRegressor(
    n_estimators=200,
    max_depth=5,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1,
)
```

Baseline XGBoost configuration:

```python
XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1,
)
```

Hyperparameters are intentionally kept as reasonable baselines rather than aggressively optimized against the limited out-of-sample period.

---

# Evaluation

## Information Coefficient

The primary metric is monthly cross-sectional Spearman Information Coefficient:

\[
IC_t
=
\operatorname{SpearmanCorr}
\left(
\hat{y}_{i,t},
R_{i,t}^{20D}
\right)
\]

The project reports:

- Mean IC
- IC standard deviation
- ICIR
- IC t-statistic
- Positive IC ratio

The emphasis is on **cross-sectional ranking ability**, rather than raw-return regression fit.

---

## Decile Portfolio Backtest

Stocks are ranked into ten groups based on predicted scores:

\[
G_1,\ldots,G_{10}
\]

with \(G_{10}\) representing the highest predicted-return stocks.

The long-short portfolio is:

\[
R_{LS}=R_{G10}-R_{G1}
\]

Backtest diagnostics include annualized return, volatility, Sharpe ratio, maximum drawdown, and win rate.

<p align="center">
  <img src="outputs/figures/ols_decile_returns.png" width="800">
</p>

---

# Factor Attribution

Factor importance is evaluated from three complementary perspectives:

### 1. Standalone IC
Measures each factor's individual cross-sectional relationship with future returns.

### 2. Rolling OLS Coefficient Stability
Measures whether each factor maintains a stable conditional direction across rolling training windows.

### 3. Leave-One-Factor-Out Ablation

For each factor \(j\):

\[
\Delta IC_j
=
IC_{\text{full}}
-
IC_{\text{without }j}
\]

A positive \(\Delta IC\) indicates that removing the factor reduces model performance.

The strongest incremental predictor was:

```text
mom_12m_1m
```

Its standalone mean IC was approximately **0.055**. Removing it reduced full-model mean IC from approximately:

\[
0.038 \rightarrow 0.022
\]

Several other technical and volume-derived factors showed weak or redundant contributions.

The attribution analysis illustrates an important distinction:

> Strong standalone performance does not necessarily imply strong incremental contribution once correlated predictors are included.

---

# Reduced-Feature Tree Robustness Test

Factor attribution suggested that nonlinear models might be particularly sensitive to weak or redundant predictors.

To investigate this, Random Forest and XGBoost were rerun using reduced 8-factor and 5-factor specifications while keeping model parameters and the validation framework fixed.

| Model | Features | Mean OOS IC | ICIR |
|---|---:|---:|---:|
| Random Forest | 15 | 0.0186 | 0.106 |
| Random Forest | 8 | 0.0226 | 0.121 |
| **Random Forest** | **5** | **0.0252** | **0.129** |
| XGBoost | 15 | 0.0091 | 0.060 |
| **XGBoost** | **8** | **0.0249** | **0.163** |
| XGBoost | 5 | 0.0239 | 0.149 |

Feature reduction improved both nonlinear models.

<p align="center">
  <img src="outputs/figures/tree_feature_reduction.png" width="800">
</p>

The effect was especially large for XGBoost:

\[
0.0091 \rightarrow 0.0249
\]

This supports the hypothesis that weak and redundant predictors contributed to nonlinear-model overfitting.

However, the best reduced tree models still remained below the full-factor OLS benchmark:

\[
IC_{OLS}=0.0381
\]

versus approximately:

\[
IC_{RF}=0.0252
\]

and:

\[
IC_{XGB}=0.0249
\]

Because feature selection was informed by prior attribution results, these reduced-feature experiments are treated as **post-hoc robustness diagnostics rather than untouched out-of-sample model-selection results**.

---

# Key Findings

### 1. Validation design was more important than model complexity

Correcting forward-label overlap materially changed model performance, particularly for flexible nonlinear models.

The result highlights the importance of point-in-time correctness in financial machine learning.

### 2. Simple linear models generalized best

OLS and Ridge achieved the strongest clean out-of-sample ranking performance.

Lasso and Elastic Net did not materially improve results, suggesting that multicollinearity was not the primary limitation to predictive performance.

### 3. Noisy predictors disproportionately affected nonlinear models

Reducing weak and redundant factors improved both Random Forest and XGBoost, substantially narrowing the gap with OLS.

### 4. More aggressive feature reduction was not always better

XGBoost improved from 15 to 8 factors but did not improve further with 5 factors.

This suggests that some individually redundant predictors may still contain useful conditional or interaction information.

### 5. The robust signal appears relatively weak and additive

Even after feature reduction, nonlinear models did not outperform OLS.

Within the current OHLCV-derived factor universe, the most robust predictive information therefore appears more consistent with a weak, continuous, additive structure than with strong nonlinear thresholds or interactions.

---

# Limitations and Future Research

The project has several important limitations:

- The final clean evaluation contains only approximately **22 monthly out-of-sample rebalance periods**, limiting statistical power.
- Most predictors are derived from the same underlying OHLCV information and may therefore contain substantial economic redundancy.
- Portfolio simulations do not fully incorporate transaction costs, market impact, borrowing costs, or capacity constraints.
- Reduced-feature experiments are post-hoc diagnostics rather than pristine model-selection tests.
- Hyperparameters were not aggressively optimized.

Potential extensions include:

- Fundamental and valuation signals
- Earnings and analyst-revision features
- Liquidity measures
- Sector-relative factors
- Market and volatility regime features
- Options-implied information
- Sector/beta neutralization
- Nested walk-forward feature selection and hyperparameter tuning
- Transaction-cost-aware portfolio construction

---

# Project Structure

```text
treasure_qcd_project/
│
├── README.md
├── requirements.txt
├── src/
├── scripts/
├── notebooks/
├── data/
└── outputs/
    ├── backtests/
    ├── diagnostics/
    └── tables/
```

The project separates data processing, factor construction, model training, evaluation, portfolio construction, and experiment orchestration into reusable modules.

---

# Technology Stack

- Python
- pandas
- NumPy
- SciPy
- statsmodels
- scikit-learn
- XGBoost
- PyArrow / Parquet
- Matplotlib

---

# Reproducibility

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run research scripts from the project root using module execution:

```bash
python -m scripts.run_ols_pipeline
```

Additional research scripts include factor attribution and reduced-feature tree robustness experiments.

---

## Disclaimer

This project is intended for quantitative research and educational purposes only. Historical research results should not be interpreted as investment advice or as estimates of achievable future investment performance.