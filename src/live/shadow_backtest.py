"""
Shadow backtest — simulates close-to-close fills for the live period.
Compares ideal execution vs actual live results to diagnose the gap.

If shadow is positive but live is negative → implementation problem
If shadow is also negative → model/regime problem
"""
from sklearn.decomposition import PCA
import pandas as pd
import numpy as np
import torch
import os
import sys

PROJECT_ROOT ="/Users/hlabidi/PycharmProjects/PythonProject/deep-stat-arb"
sys.path.insert(0, PROJECT_ROOT)

from src.models.cnn_transformer import CNNTransformer
from src.factors.residuals import compute_residuals
from src.data.famafrench import get_ff_factors, get_risk_free_rate

# ── configuration ─────────────────────────────────────────────
LIVE_START     = "2026-09-14"
LIVE_END       = "2026-10-05"
PORTFOLIO_SIZE = 500_000
MODEL_PATH     = os.path.join(PROJECT_ROOT, "src/checkpoints/cnn_window_5.pt")
PRICES_PATH    = os.path.join(
    PROJECT_ROOT,
    "src/data/providers/data/sharadar/prices.parquet"
)

# ── load prices ───────────────────────────────────────────────
print("Loading prices...")
prices_full = pd.read_parquet(PRICES_PATH)
print(f"Full prices: {prices_full.shape}")
print(f"Date range: {prices_full.index[0].date()} → "
      f"{prices_full.index[-1].date()}")

# use 120 days before live period for residual estimation
estimation_start = (
    pd.Timestamp(LIVE_START) - pd.Timedelta(days=120)
).strftime("%Y-%m-%d")

prices_window = prices_full.loc[estimation_start:]
print(f"\nEstimation window: {prices_window.index[0].date()} → "
      f"{prices_window.index[-1].date()}")
print(f"Window shape: {prices_window.shape}")

# top 550 stocks by data completeness
nan_counts    = prices_window.isnull().sum()
top_550       = nan_counts.nsmallest(550).index.tolist()
prices_window = prices_window[top_550]
print(f"Using top 550 stocks")

# ── compute residuals ─────────────────────────────────────────
print("\nComputing residuals...")
rf = get_risk_free_rate(estimation_start, LIVE_END)
rf.index = rf.index.to_timestamp()

returns = prices_window.pct_change().dropna(how="all")
rf_aligned  = rf.reindex(returns.index).ffill()
excess  = returns.subtract(rf_aligned, axis=0)


print("Computing PCA factors (no lag, always current)...")
returns_filled = excess.fillna(0)
pca            = PCA(n_components=5)
pca_loadings   = pca.fit_transform(returns_filled)
factors        = pd.DataFrame(
    pca_loadings,
    index        = returns_filled.index,
    columns      = ["PC1", "PC2", "PC3", "PC4", "PC5"]
)
print(f"PCA factors: {factors.shape}")
print(f"PCA factors date range: {factors.index[0].date()} → "
      f"{factors.index[-1].date()}")

residuals = compute_residuals(excess, factors, window=30)
print(f"Residuals: {residuals.shape}")
print(f"Residuals date range: {residuals.index[0].date()} → "
      f"{residuals.index[-1].date()}")

# ── slice live period ─────────────────────────────────────────
live_mask = (
    (residuals.index >= pd.Timestamp(LIVE_START)) &
    (residuals.index <= pd.Timestamp(LIVE_END))
)
live_residuals = residuals.loc[live_mask]
print(f"\nLive period residuals: {len(live_residuals)} days")

if len(live_residuals) == 0:
    print("\nERROR: No residuals found for live period.")
    print("Last 10 residual dates:")
    print(residuals.index[-10:])
    print("\nThis means prices don't cover the live period.")
    print("Check that Sharadar prices include Sep-Oct 2026.")
    sys.exit(1)

print(f"Live dates: {live_residuals.index[0].date()} → "
      f"{live_residuals.index[-1].date()}")

# ── load model ────────────────────────────────────────────────
print(f"\nLoading model from {MODEL_PATH}...")
model = CNNTransformer(lookback=30, D=8, Dsize=2, H=4)
model.load_state_dict(
    torch.load(MODEL_PATH, map_location="cpu")
)
model.eval()
print("Model loaded")

# ── shadow backtest loop ──────────────────────────────────────
print("\nRunning shadow backtest (close-to-close fills)...")
cum_resid = residuals.cumsum()
daily_pnl = []
dates     = []
win_days  = []

for i in range(1, len(live_residuals)):
    # signal computed at close of day i-1
    signal_date = live_residuals.index[i - 1]

    # get last 30 days of cumulative residuals up to signal date
    window_data = cum_resid.loc[:signal_date].iloc[-30:]

    if len(window_data) < 30:
        print(f"  Skipping {signal_date.date()}: "
              f"only {len(window_data)} days in window")
        continue

    # build windows for each stock
    windows = []
    tickers = []

    for ticker in live_residuals.columns:
        w = window_data[ticker].values
        if np.isnan(w).sum() > 15:  # skip if >50% NaN
            continue
        w = pd.Series(w).ffill().bfill().values
        windows.append(w)
        tickers.append(ticker)

    if len(windows) < 10:
        print(f"  Skipping {signal_date.date()}: "
              f"only {len(windows)} valid stocks")
        continue

    # run model
    with torch.no_grad():
        raw_weights = model(
            torch.tensor(
                np.array(windows), dtype=torch.float32
            )
        ).numpy()

    # normalize weights
    abs_sum = np.abs(raw_weights).sum()
    if abs_sum > 0:
        raw_weights = raw_weights / abs_sum

    weights = pd.Series(raw_weights, index=tickers)

    # P&L at close of next day (ideal close-to-close fill)
    fill_date    = live_residuals.index[i]
    next_returns = live_residuals.loc[fill_date]

    # align weights with available returns
    common_tickers = weights.index.intersection(next_returns.index)
    w = weights.loc[common_tickers]
    r = next_returns.loc[common_tickers].fillna(0)

    day_pnl = (w * r).sum() * PORTFOLIO_SIZE
    daily_pnl.append(day_pnl)
    dates.append(fill_date)
    win_days.append(day_pnl > 0)

    print(f"  {fill_date.date()}: ${day_pnl:+,.0f}  "
          f"({'WIN' if day_pnl > 0 else 'LOSS'})")

# ── results ───────────────────────────────────────────────────
if not daily_pnl:
    print("\nNo P&L computed — check data coverage")
    sys.exit(1)

pnl_series = pd.Series(daily_pnl, index=dates)
total_pnl  = pnl_series.sum()
mean_pnl   = pnl_series.mean()
std_pnl    = pnl_series.std()
sharpe     = (mean_pnl / std_pnl * np.sqrt(252)
              if std_pnl > 0 else 0)
win_rate   = np.mean(win_days)

print(f"\n{'='*55}")
print(f"SHADOW BACKTEST RESULTS (close-to-close, no costs)")
print(f"{'='*55}")
print(f"Period:            {LIVE_START} → {LIVE_END}")
print(f"Trading days:      {len(pnl_series)}")
print(f"Total P&L:         ${total_pnl:+,.0f}")
print(f"Mean daily P&L:    ${mean_pnl:+,.0f}")
print(f"Std daily P&L:     ${std_pnl:,.0f}")
print(f"Win rate:          {win_rate:.1%}")
print(f"Annualized Sharpe: {sharpe:.2f}")
print(f"{'='*55}")

# ── compare to live ───────────────────────────────────────────
live_pnl   = -11_300  # your actual live loss
gap        = total_pnl - live_pnl

print(f"\nCOMPARISON:")
print(f"  Shadow P&L (ideal):  ${total_pnl:+,.0f}")
print(f"  Live P&L (actual):   ${live_pnl:+,.0f}")
print(f"  Gap (costs+timing):  ${gap:+,.0f}")
print(f"{'='*55}")

if total_pnl > 0 and live_pnl < 0:
    print("\nDIAGNOSIS: Implementation problem")
    print("  Shadow positive, live negative")
    print("  Causes: execution timing, transaction costs,")
    print("          FX exposure, partial fills")
    print("  Fix: switch to market-on-close orders")
elif total_pnl < 0 and live_pnl < 0:
    print("\nDIAGNOSIS: Model/regime problem")
    print("  Both shadow and live negative")
    print("  Causes: alpha decay, regime change,")
    print("          look-ahead bias in training")
    print("  Fix: retrain production model on 2002-2026")
else:
    print("\nDIAGNOSIS: Results inconclusive")
    print("  Check data coverage and model loading")