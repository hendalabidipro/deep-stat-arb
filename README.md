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
