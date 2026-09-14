"""
Order manager — converts portfolio weights to IBKR orders.

Flow:
    1. Take target weights from signal_generator
    2. Get current positions from IBKR
    3. Compute delta (what needs to change)
    4. Convert delta to share counts
    5. Send orders to IBKR

Capital management:
    - Only uses PORTFOLIO_SIZE of the total account
    - Leaves remainder as cash buffer
    - Never sends orders below MIN_ORDER_VALUE (avoid tiny trades)
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from ib_insync import IB, Stock, Order, MarketOrder, LimitOrder
import math

# ── configuration ─────────────────────────────────────────────
PORTFOLIO_SIZE  = 500_000   # USD — strategy capital
MIN_ORDER_VALUE = 100       # USD — ignore trades smaller than this
MAX_POSITION_PCT = 0.02     # 2% max per stock (risk limit)


def get_current_positions(ib: IB) -> pd.Series:
    """
    Returns current share counts from IBKR.
    Positive = long, negative = short.

    Returns pd.Series indexed by ticker symbol.
    """
    positions = ib.positions()

    if not positions:
        print("No current positions (fresh account)")
        return pd.Series(dtype=float)

    pos_dict = {}
    for pos in positions:
        ticker = pos.contract.symbol
        shares = pos.position
        pos_dict[ticker] = shares

    return pd.Series(pos_dict)


def get_current_prices(
        ib: IB,
        tickers: list[str],
) -> pd.Series:
    """
    Gets prices from Sharadar cache (fast, reliable).
    Falls back to IBKR for any missing tickers.
    """
    import os
    sharadar_path = os.path.join(
        os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))
        )),
        "src/data/providers/data/sharadar/prices.parquet"
    )

    # get latest prices from Sharadar
    prices_df = pd.read_parquet(sharadar_path)
    latest    = prices_df.iloc[-1]
    prices    = latest[latest.index.isin(tickers)].dropna()

    print(f"  Got {len(prices)} prices from Sharadar "
          f"(date: {prices_df.index[-1].date()})")

    # check for missing tickers
    missing = [t for t in tickers if t not in prices.index]
    if missing:
        print(f"  {len(missing)} tickers not in Sharadar — skipping")

    return prices


def compute_target_shares(
        weights: pd.Series,
        prices: pd.Series,
        portfolio_size: float = PORTFOLIO_SIZE,
) -> pd.Series:
    """
    Converts portfolio weights to target share counts.

    ParametersreqMktData
    ----------
    weights        : pd.Series, signed weights summing to 1
    prices         : pd.Series, current prices per share
    portfolio_size : total USD to deploy

    Returns
    -------
    target_shares : pd.Series, signed share counts
                    positive = long, negative = short
    """
    # align weights and prices
    common  = weights.index.intersection(prices.index)
    weights = weights.loc[common]
    prices  = prices.loc[common]

    # apply max position cap
    weights = weights.clip(
        lower=-MAX_POSITION_PCT,
        upper=MAX_POSITION_PCT
    )

    # renormalize after clipping
    abs_sum = weights.abs().sum()
    if abs_sum > 0:
        weights = weights / abs_sum

    # convert to dollar amounts
    dollar_amounts = weights * portfolio_size

    # convert to shares (round to whole numbers)
    target_shares = (dollar_amounts / prices).apply(
        lambda x: math.floor(x) if x >= 0 else math.ceil(x)
    )

    # remove zero positions
    target_shares = target_shares[target_shares != 0]

    return target_shares


def compute_order_delta(
        target_shares: pd.Series,
        current_shares: pd.Series,
) -> pd.Series:
    """
    Computes the trades needed to move from current to target.

    delta > 0 → BUY
    delta < 0 → SELL / SHORT

    Filters out small trades below MIN_ORDER_VALUE.
    """
    # combine all tickers from both
    all_tickers = target_shares.index.union(current_shares.index)

    delta = pd.Series(0.0, index=all_tickers)

    for ticker in all_tickers:
        target  = target_shares.get(ticker, 0)
        current = current_shares.get(ticker, 0)
        delta[ticker] = target - current

    # remove no-change positions
    delta = delta[delta != 0]

    return delta


def send_orders(
        ib: IB,
        delta: pd.Series,
        prices: pd.Series,
        dry_run: bool = True,
) -> list:
    """
    Sends orders to IBKR.

    Parameters
    ----------
    ib      : connected IB instance
    delta   : signed share counts to trade
    prices  : current prices (used to filter small orders)
    dry_run : if True, prints orders but does NOT send to IBKR
              ALWAYS use dry_run=True first to verify orders

    Returns
    -------
    list of order summaries
    """
    orders_sent = []

    print(f"\n{'='*50}")
    print(f"{'DRY RUN — ' if dry_run else ''}ORDERS TO SEND: "
          f"{len(delta)}")
    print(f"{'='*50}")

    for ticker, shares in delta.items():
        if shares == 0:
            continue

        # filter tiny orders
        price = prices.get(ticker, 0)
        if price > 0:
            order_value = abs(shares) * price
            if order_value < MIN_ORDER_VALUE:
                print(f"  SKIP {ticker}: ${order_value:.0f} < "
                      f"${MIN_ORDER_VALUE} minimum")
                continue

        action = "BUY" if shares > 0 else "SELL"
        qty    = abs(int(shares))

        print(f"  {action:4s} {qty:6d} shares of {ticker:6s} "
              f"@ ~${price:.2f} "
              f"= ~${qty * price:,.0f}")

        if not dry_run:
            try:
                contract = Stock(ticker, "SMART", "USD")
                ib.qualifyContracts(contract)

                # use market order for simplicity
                # for live trading consider limit orders
                order = MarketOrder(action, qty)
                order.tif = 'DAY'
                order.outsideRth = False
                trade = ib.placeOrder(contract, order)
                orders_sent.append({
                    "ticker": ticker,
                    "action": action,
                    "qty"   : qty,
                    "trade" : trade,
                })
                print(f"    → Order placed: {trade.order.orderId}")

            except Exception as e:
                print(f"    → FAILED: {e}")
        else:
            orders_sent.append({
                "ticker": ticker,
                "action": action,
                "qty"   : qty,
            })

    print(f"{'='*50}")
    print(f"Total orders: {len(orders_sent)}")

    long_orders  = sum(1 for o in orders_sent if o["action"] == "BUY")
    short_orders = sum(1 for o in orders_sent if o["action"] == "SELL")
    print(f"  Buy orders : {long_orders}")
    print(f"  Sell orders: {short_orders}")

    return orders_sent


def run_rebalance(
        ib: IB,
        weights: pd.Series,
        dry_run: bool = True,
) -> list:
    """
    Main function — runs the full rebalancing pipeline.

    Parameters
    ----------
    ib       : connected IB instance
    weights  : target weights from signal_generator
    dry_run  : True = print only, False = actually send orders

    Returns list of orders placed.
    """
    print("\n--- ORDER MANAGER ---")
    print(f"Mode: {'DRY RUN' if dry_run else 'LIVE TRADING'}")
    print(f"Portfolio size: ${PORTFOLIO_SIZE:,}")

    # step 1: get current positions
    print("\nStep 1: Getting current positions...")
    current_shares = get_current_positions(ib)
    print(f"  Current positions: {len(current_shares)} stocks")

    # step 2: get current prices for target tickers
    print("\nStep 2: Getting current prices...")
    all_tickers = list(weights.index)
    prices      = get_current_prices(ib, all_tickers)
    print(f"  Got prices for {len(prices)} stocks")

    # step 3: compute target shares
    print("\nStep 3: Computing target shares...")
    target_shares = compute_target_shares(weights, prices)
    print(f"  Target: {len(target_shares)} positions")
    print(f"  Long:   {(target_shares > 0).sum()}")
    print(f"  Short:  {(target_shares < 0).sum()}")

    # step 4: compute delta
    print("\nStep 4: Computing order delta...")
    delta = compute_order_delta(target_shares, current_shares)
    print(f"  Orders needed: {len(delta)}")

    # step 5: send orders
    orders = send_orders(ib, delta, prices, dry_run=dry_run)

    return orders


if __name__ == "__main__":
    """
    Test order manager in dry run mode.
    Requires TWS running on port 7497.
    """
    import sys, os
    sys.path.insert(0, os.path.join(
        os.path.dirname(__file__), "..", ".."
    ))

    from ib_insync import IB, util
    from src.live.ibkr_connection import connect_ibkr

    # connect to IBKR
    util.startLoop()
    ib = connect_ibkr(port=7497)

    # fake weights for testing — replace with real signals later
    test_weights = pd.Series({
        "AAPL": 0.004,
        "MSFT": 0.003,
        "NVDA": -0.005,
        "CVS" : -0.002,
        "XOM" : 0.001,
    })

    # always dry_run=True first
    orders = run_rebalance(ib, test_weights, dry_run=True)

    ib.disconnect()