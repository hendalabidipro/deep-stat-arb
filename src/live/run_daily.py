"""
Daily trading loop — runs every day after market close.

Schedule: 4:30 PM ET (10:30 PM Paris time)
What it does:
    1. Connects to IBKR TWS
    2. Downloads recent prices
    3. Generates signals via CNN+Transformer
    4. Computes orders needed
    5. Sends orders to paper account DUQ183292
    6. Logs performance

Run manually:
    python -m src.live.run_daily

Run automatically (add to crontab):
    30 22 * * 1-5 cd /path/to/project && python -m src.live.run_daily
"""
from __future__ import annotations
import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
import json

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, PROJECT_ROOT)

from ib_insync import IB, util
from src.live.ibkr_connection import connect_ibkr, get_account_value
from src.live.signal_generator import load_model, compute_signals
from src.live.order_manager import run_rebalance

PAPER_ACCOUNT  = "DUQ183292"
PORTFOLIO_SIZE = 500_000      # USD to deploy
LOG_DIR        = os.path.join(PROJECT_ROOT, "logs")
DRY_RUN        = False        # True = print only, False = send orders


def log_daily_results(
        account_value: dict,
        weights: pd.Series,
        orders: list,
        date: str,
):
    """
    Saves daily results to a JSON log file.
    Used to track performance over time.
    """
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f"{date}.json")

    log = {
        "date"         : date,
        "account_value": account_value,
        "n_positions"  : len(weights),
        "n_long"       : int((weights > 0).sum()),
        "n_short"      : int((weights < 0).sum()),
        "n_orders"     : len(orders),
        "top_long"     : weights.nlargest(5).to_dict(),
        "top_short"    : weights.nsmallest(5).to_dict(),
    }

    with open(log_path, "w") as f:
        json.dump(log, f, indent=2, default=str)

    print(f"Daily log saved: {log_path}")


def run_daily():
    """
    Main daily trading function.
    Call this every day after market close.
    """
    today = datetime.now().strftime("%Y-%m-%d")
    print(f"\n{'='*60}")
    print(f"DAILY TRADING RUN — {today}")
    print(f"Account: {PAPER_ACCOUNT}")
    print(f"Mode: {'DRY RUN' if DRY_RUN else 'LIVE PAPER TRADING'}")
    print(f"{'='*60}")

    # ── step 1: connect to IBKR ───────────────────────────────
    print("\nStep 1: Connecting to IBKR...")
    util.startLoop()
    ib = connect_ibkr(port=7497)

    # ── step 2: get account value ─────────────────────────────
    print("\nStep 2: Getting account value...")
    account_value = get_account_value(ib)
    for k, v in account_value.items():
        print(f"  {k}: ${v:,.2f}")

    # ── step 3: load prices ───────────────────────────────────
    # ── step 3: update and load prices ───────────────────────────
    print("\nStep 3: Updating prices from Sharadar...")
    from src.data.providers.sharadar_provider import (
        get_sharadar_tickers, get_sharadar_prices
    )

    cache_path = os.path.join(
        PROJECT_ROOT,
        "src/data/providers/data/sharadar/prices.parquet"
    )
    existing = pd.read_parquet(cache_path)
    today = datetime.now().strftime("%Y-%m-%d")
    last_date = existing.index[-1].strftime("%Y-%m-%d")

    if last_date < today:
        print(f"  Updating {last_date} → {today}...")
        universe = get_sharadar_tickers()
        tickers = universe['ticker'].tolist()
        new_prices = get_sharadar_prices(
            tickers=tickers,
            start=last_date,
            end=today,
            batch_size=10,
        )
        updated = pd.concat([existing, new_prices])
        updated = updated[~updated.index.duplicated(keep='last')]
        updated.to_parquet(cache_path)
        prices = updated
        print(f"  Prices updated to {today}")
    else:
        prices = existing
        print(f"  Prices already up to date ({last_date})")

    prices = prices.iloc[-250:]
    print(f"  Using {prices.shape[1]} stocks, "
          f"{prices.shape[0]} days")

    # ── step 4: generate signals ──────────────────────────────
    print("\nStep 4: Generating signals...")
    model   = load_model()
    weights = compute_signals(prices, model)

    # ── step 5: rebalance portfolio ───────────────────────────
    print("\nStep 5: Rebalancing portfolio...")
    orders = run_rebalance(ib, weights, dry_run=DRY_RUN)

    # ── step 6: log results ───────────────────────────────────
    print("\nStep 6: Logging results...")
    log_daily_results(account_value, weights, orders, today)

    # ── done ──────────────────────────────────────────────────
    ib.disconnect()
    print(f"\n{'='*60}")
    print(f"DONE — {datetime.now().strftime('%H:%M:%S')}")
    print(f"{'='*60}")


if __name__ == "__main__":
    run_daily()