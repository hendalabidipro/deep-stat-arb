"""
Daily signal generator for live paper trading.
Loads trained CNN+Transformer and generates portfolio weights
from recent price data fetched from IBKR.

Run every day after market close (4:30 PM ET).
"""
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd
import torch
from datetime import datetime, timedelta

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, PROJECT_ROOT)

from src.models.cnn_transformer import CNNTransformer
from src.data.famafrench import get_ff_factors, get_risk_free_rate

LOOKBACK      = 30
FACTOR_WINDOW = 30
FACTOR_COLS   = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]

# use window 5 model — trained on most recent data (2018-2021)
# most relevant for current market conditions
MODEL_PATH = os.path.join(
    PROJECT_ROOT, "src/checkpoints", "cnn_window_5.pt"
)


def load_model() -> CNNTransformer:
    model = CNNTransformer(lookback=LOOKBACK, D=8, Dsize=2, H=4)
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location="cpu")
    )
    model.eval()
    print(f"Model loaded: {MODEL_PATH}")
    return model


def get_prices_from_ibkr(
        ib,
        tickers: list[str],
        n_days: int = 120,
) -> pd.DataFrame:
    """
    Downloads recent daily adjusted prices from IBKR.
    Free with your account — no extra subscription needed.
    """
    from ib_insync import Stock
    import datetime as dt

    all_prices = {}
    failed     = []

    print(f"Downloading {n_days}-day history for "
          f"{len(tickers)} tickers from IBKR...")

    for i, ticker in enumerate(tickers):
        if i % 50 == 0:
            print(f"  {i}/{len(tickers)}...")
        try:
            contract = Stock(ticker, "SMART", "USD")
            bars = ib.reqHistoricalData(
                contract,
                endDateTime="",
                durationStr=f"{n_days} D",
                barSizeSetting="1 day",
                whatToShow="ADJUSTED_LAST",
                useRTH=True,
                formatDate=1,
            )
            if bars:
                df = pd.DataFrame(
                    [(b.date, b.close) for b in bars],
                    columns=["date", ticker]
                ).set_index("date")
                df.index = pd.to_datetime(df.index)
                all_prices[ticker] = df[ticker]
        except Exception:
            failed.append(ticker)

    if failed:
        print(f"  {len(failed)} tickers failed")

    prices = pd.DataFrame(all_prices).sort_index()
    print(f"Got prices: {prices.shape}")
    return prices


def compute_signals(
        prices: pd.DataFrame,
        model: CNNTransformer,
) -> pd.Series:
    """
    Full pipeline: prices → residuals → windows → weights.
    """
    today = datetime.now()
    start = (today - timedelta(days=180)).strftime("%Y-%m-%d")
    end   = today.strftime("%Y-%m-%d")

    # excess returns
    returns = prices.pct_change().dropna(how="all")
    rf = get_risk_free_rate(start, end)
    rf.index = rf.index.to_timestamp()
    common = returns.index.intersection(rf.index)
    excess = returns.loc[common].subtract(rf.loc[common], axis=0)

    # factors
    factors = get_ff_factors(start, end, model="5factor")
    factors.index = factors.index.to_timestamp()
    factors = factors[FACTOR_COLS]

    # residuals
    from src.factors.residuals import compute_residuals
    residuals = compute_residuals(excess, factors, window=FACTOR_WINDOW)
    print(f"DEBUG prices shape: {prices.shape}")
    print(f"DEBUG prices date range: {prices.index[0]} → {prices.index[-1]}")
    print(f"DEBUG excess shape: {excess.shape}")
    print(f"DEBUG factors shape: {factors.shape}")
    print(f"DEBUG common dates: {len(common)}")
    print(f"DEBUG residuals shape: {residuals.shape}")
    if len(residuals) < LOOKBACK + 1:
        raise ValueError(f"Not enough data: {len(residuals)} days")

    # build windows — last 30 days of cumulative residuals
    cum_resid = residuals.cumsum()
    windows   = []
    tickers   = []

    for ticker in residuals.columns:
        window = cum_resid[ticker].values[-LOOKBACK:]
        if np.isnan(window).sum() > LOOKBACK // 2:
            continue
        window = pd.Series(window).ffill().bfill().values
        windows.append(window)
        tickers.append(ticker)

    windows_tensor = torch.tensor(
        np.array(windows), dtype=torch.float32
    )

    # model inference
    model.eval()
    with torch.no_grad():
        raw_weights = model(windows_tensor).numpy()

    # normalize
    abs_sum = np.abs(raw_weights).sum()
    if abs_sum > 0:
        raw_weights = raw_weights / abs_sum

    weights = pd.Series(raw_weights, index=tickers)

    print(f"\nSignals generated for {len(weights)} stocks")
    print(f"  Long : {(weights > 0).sum()} "
          f"({(weights > 0).mean():.1%})")
    print(f"  Short: {(weights < 0).sum()} "
          f"({(weights < 0).mean():.1%})")
    print(f"  Top 5 long:  {weights.nlargest(5).index.tolist()}")
    print(f"  Top 5 short: {weights.nsmallest(5).index.tolist()}")

    return weights


if __name__ == "__main__":
    # test without IBKR — use recent Sharadar data
    prices = pd.read_parquet(
        os.path.join(
            PROJECT_ROOT,
            "src/data/providers/data/sharadar/prices.parquet"
        )
    )
    # use last 120 days
    prices = prices.iloc[-250:]

    model   = load_model()
    weights = compute_signals(prices, model)

    print("\nTop 10 long positions:")
    print(weights.nlargest(10))
    print("\nTop 10 short positions:")
    print(weights.nsmallest(10))