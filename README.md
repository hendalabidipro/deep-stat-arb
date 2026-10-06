# deep-stat-arb
Deep Learning Statistical Arbitrage | CNN+Transformer | Live paper trading on IBKR
# Deep Learning Statistical Arbitrage

A market-neutral equity trading strategy using CNN+Transformer architecture,
trained end-to-end on a Sharpe ratio objective. Currently running live on an
Interactive Brokers paper portfolio ($500k simulated capital).

## Strategy Overview

The strategy exploits temporary mispricings in US large-cap equities by:

1. **Constructing arbitrage portfolios** — rolling OLS regression on
   Fama-French / PCA factors to extract stock-specific residuals
2. **Extracting trading signals** — CNN detects local price patterns,
   Transformer captures global temporal dependencies across 30-day windows
3. **Optimizing allocation** — end-to-end training on Sharpe ratio objective
   (not standard MSE), so the model learns to trade profitably, not just predict

## Results

### Rolling Window Backtest (Sharadar, 2006–2026)
Survivorship-bias-free universe, 550 US large/mega cap stocks,
5 non-overlapping windows, every prediction genuinely out-of-sample.

| Window | Period    | Sharpe | Ann. Return | Ann. Vol |
|--------|-----------|--------|-------------|----------|
| W1     | 2006–2009 |  6.40  |   30.0%     |  4.69%   |
| W2     | 2010–2013 |  6.71  |   14.2%     |  2.12%   |
| W3     | 2014–2017 |  4.71  |   17.4%     |  3.69%   |
| W4     | 2018–2021 |  4.07  |   20.5%     |  5.04%   |
| W5     | 2022–2026 |  5.81  |   25.1%     |  4.32%   |
| **Overall** | **2006–2026** | **5.22** | **21.5%** | **4.12%** |

### Model Comparison (yfinance baseline, 2021–2024)
| Model             | Sharpe | Ann. Return | Note                    |
|-------------------|--------|-------------|-------------------------|
| OU + Threshold    | -0.13  |  -0.37%     | Parametric baseline     |
| Fourier + FFN     |  0.95  |   4.53%     | Pre-specified signal    |
| CNN + Transformer |  6.39  |  18.43%     | Deep learning signal    |

### Live Paper Trading (IBKR, started September 14 2026)
- Account: DUQ183292 (Interactive Brokers paper trading)
- Capital deployed: $500,000
- Universe: ~878 US large-cap stocks, ~50% long / 50% short
- Daily rebalancing via market-on-close orders
- Track record: ongoing — started September 2026

## Architecture

30-day cumulative residuals
│
▼
CNN (2 layers, D=8 filters, kernel size=2)
"What local patterns exist and when?"
│
▼ 30 × 8 matrix
Transformer (H=4 attention heads)
"How do local patterns relate globally?"
│
▼ 8-dimensional signal
FFN allocation layer
"Given this signal, what portfolio weight?"
│
▼
Portfolio weight for this stock tomorrow


Training objective: **negative Sharpe ratio** (not MSE)
- Backpropagates through portfolio weights directly
- Model learns trading profitability, not return prediction

## Known Deviations from Original Paper

| Paper (Guijarro-Ordonez et al.) | This Implementation |
|---------------------------------|---------------------|
| CRSP data, survivorship-bias-free | Sharadar SEP (partially addressed) |
| IPCA 5 conditional factors | PCA 5 / Fama-French 5 factors |
| 1998–2016 evaluation period | Extended to 2026 |
| ~550 stocks by market cap filter | Top 550 by data completeness |
| 8 NVIDIA GPUs | MacBook M-series (MPS) |

## Project Structure
src/
data/
famafrench.py # Fama-French factors + RF rate
universe.py # S&P 500 universe (yfinance)
prices.py # adjusted prices + returns
providers/
sharadar_provider.py # Sharadar clean data adapter
factors/
residuals.py # rolling OLS residual computation
models/
dataset.py # sliding window dataset
fourier_ffn.py # Fourier+FFN benchmark + Sharpe loss
cnn_transformer.py # CNN+Transformer architecture
train.py # 5-window rolling backtest
backtest/
ou_threshold.py # OU+Threshold parametric benchmark
report.py # performance summary
live/
ibkr_connection.py # IBKR TWS connection manager
signal_generator.py # daily signal generation
order_manager.py # weights → IBKR orders
run_daily.py # daily orchestrator


## How to Run

```bash
# install dependencies
pip install -r requirements.txt

# set environment variables
cp .env.example .env
# add your NASDAQ_API_KEY and configure paths

# run backtest
python -m src.models.train

# run daily live trading (requires TWS open on port 7497)
python -m src.live.run_daily

# run shadow backtest (diagnose live vs backtest gap)
python src/live/shadow_backtest.py
```

## Key Design Decisions

**Why Sharpe loss instead of MSE?**
Standard ML minimizes prediction error. This model optimizes
the portfolio's Sharpe ratio directly — backpropagating through
portfolio weights into model parameters. The paper shows this
produces significantly better trading performance.

**Why rolling window backtest?**
A fixed train/test split lets the model go stale as market
regimes change. Rolling windows retrain every 4 years on the
most recent data — every prediction is genuinely out-of-sample.

**Why PCA factors for live trading?**
Fama-French factors have a 35-day publication lag, contaminating
live residuals with stale factor exposure. PCA factors are computed
directly from price data — zero lag, always current.

## Shadow Backtest Diagnosis

A key finding from live trading analysis:
Shadow (close-to-close, ideal fills): +$6,701 Sharpe +7.06
Live (open fills, high turnover): -$11,300 Sharpe -2.80
Gap: $18,001 over 14 trading days


Diagnosis: **implementation problem, not signal problem.**
The signal is generating genuine alpha. Losses attributed to:
- Execution timing (open vs close fills) — ~57%
- Transaction costs (~300 orders/day × $1 minimum) — ~23%
- FX exposure (EUR account trading USD stocks) — ~20%

Fix applied: switched to market-on-close (MOC) orders.

## Requirements
Python 3.11
PyTorch (MPS support for Apple Silicon)
pandas, numpy, scipy, scikit-learn
pandas-datareader (Fama-French data)
nasdaq-data-link (Sharadar data)
ib_insync (Interactive Brokers API)


## References

Guijarro-Ordonez, J., Pelger, M., & Zanotti, G. (2025).
Deep Learning Statistical Arbitrage.
*Management Science*, 72(9), 7502–7549.
https://doi.org/10.1287/mnsc.2022.03132
