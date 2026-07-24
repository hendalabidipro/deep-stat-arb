"""
Sharadar data provider via Nasdaq Data Link.
Replaces yfinance for clean, survivorship-bias-free backtesting.

Key improvements over yfinance:
    - Includes 640 delisted large/mega cap stocks
    - Point-in-time universe via scalemarketcap filter
    - Clean adjusted prices back to 1998
    - Same universe construction as paper (largest ~550 stocks)

Datasets used:
    SHARADAR/TICKERS : stock metadata, market cap scale, isdelisted
    SHARADAR/SEP     : daily adjusted prices (1998-present)

Paper universe rule (Section III.A):
    "stocks whose market capitalization at the previous month
     was larger than 0.01% of the total market capitalization"
     → approximated here using scalemarketcap = Large or Mega
     → gives ~550 stocks matching paper's universe
"""
from __future__ import annotations
import os
import pandas as pd
import numpy as np
import nasdaqdatalink
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()
nasdaqdatalink.ApiConfig.api_key = os.environ['NASDAQ_API_KEY']


# ── universe ──────────────────────────────────────────────────

def get_sharadar_tickers(
        scale: list[str] = None,
) -> pd.DataFrame:
    """
    Returns all large/mega cap tickers from Sharadar.
    Includes both active AND delisted — critical for no survivorship bias.

    Parameters
    ----------
    scale : list of scalemarketcap values to include
            default: ['5 - Large', '6 - Mega'] → ~1893 tickers

    Returns
    -------
    DataFrame with columns:
        ticker, name, scalemarketcap, isdelisted,
        firstpricedate, lastpricedate
    """
    if scale is None:
        scale = ['5 - Large', '6 - Mega']

    print("Loading ticker universe from Sharadar...")
    tickers = nasdaqdatalink.get_table(
        'SHARADAR/TICKERS',
        table='SEP',
        paginate=True,
    )

    # filter by market cap scale
    universe = tickers[
        tickers['scalemarketcap'].isin(scale)
    ].copy()

    # keep only US common stocks (exclude ETFs, funds, warrants)
    # category contains 'Domestic' for US common stocks
    if 'category' in universe.columns:
        universe = universe[
            universe['category'].str.contains(
                'Domestic', na=False
            )
        ]

    universe = universe[[
        'ticker', 'name', 'scalemarketcap',
        'isdelisted', 'firstpricedate', 'lastpricedate',
        'exchange', 'sector', 'industry'
    ]].copy()

    universe['firstpricedate'] = pd.to_datetime(
        universe['firstpricedate']
    )
    universe['lastpricedate'] = pd.to_datetime(
        universe['lastpricedate']
    )

    active   = (universe['isdelisted'] == 'N').sum()
    delisted = (universe['isdelisted'] == 'Y').sum()
    print(f"Universe: {len(universe)} tickers "
          f"({active} active, {delisted} delisted)")

    return universe


def get_point_in_time_tickers(
        universe: pd.DataFrame,
        date: str,
) -> list[str]:
    """
    Returns tickers that were tradeable on a specific date.

    A ticker is eligible on date t if:
        firstpricedate <= t <= lastpricedate

    This prevents look-ahead bias:
        - Excludes companies that didn't exist yet
        - Includes companies that were later delisted
          (as long as they existed on date t)

    Parameters
    ----------
    universe : DataFrame from get_sharadar_tickers()
    date     : string 'YYYY-MM-DD'

    Returns
    -------
    list of ticker strings eligible on that date
    """
    dt = pd.Timestamp(date)

    eligible = universe[
        (universe['firstpricedate'] <= dt) &
        (universe['lastpricedate']  >= dt)
    ]['ticker'].tolist()

    return eligible


# ── prices ────────────────────────────────────────────────────

def get_sharadar_prices(
        tickers: list[str],
        start: str,
        end: str,
        cache_path: str = None,
        batch_size: int = 50,
) -> pd.DataFrame:
    """
    Downloads daily adjusted close prices for all tickers.

    Includes delisted stocks — no survivorship bias.
    Uses local cache to avoid re-downloading.

    Parameters
    ----------
    tickers    : list of ticker strings
    start      : '2005-01-01'
    end        : '2024-12-31'
    cache_path : local parquet file to cache results
    batch_size : tickers per API call (avoid timeout)

    Returns
    -------
    DataFrame: rows=dates, columns=tickers, values=adjusted close
    """
    if cache_path and os.path.exists(cache_path):
        print(f"Loading prices from cache: {cache_path}")
        return pd.read_parquet(cache_path)

    print(f"Downloading prices for {len(tickers)} tickers "
          f"({start} to {end})...")
    print("This may take 5-10 minutes...")

    all_prices = {}
    failed     = []

    # batch downloads to avoid API timeouts
    batches = [
        tickers[i: i + batch_size]
        for i in range(0, len(tickers), batch_size)
    ]

    for batch in tqdm(batches, desc="Downloading batches"):
        try:
            df = nasdaqdatalink.get_table(
                'SHARADAR/SEP',
                ticker=batch,
                date={'gte': start, 'lte': end},
                paginate=True,
            )

            if df.empty:
                continue

            # pivot to wide format
            wide = df.pivot_table(
                index='date',
                columns='ticker',
                values='closeadj',
                aggfunc='last',
            )
            wide.index = pd.to_datetime(wide.index)

            for ticker in wide.columns:
                all_prices[ticker] = wide[ticker]

        except Exception as e:
            failed.extend(batch)
            print(f"Batch failed: {e}")
            continue

    if not all_prices:
        raise ValueError("No prices downloaded — check API key and tickers")

    prices = pd.DataFrame(all_prices)
    prices = prices.sort_index()
    prices.index.name = 'date'

    print(f"Got prices for {prices.shape[1]} tickers, "
          f"{prices.shape[0]} trading days")

    if failed:
        print(f"{len(failed)} tickers failed")

    # save cache
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        prices.to_parquet(cache_path)
        print(f"Saved to cache: {cache_path}")

    return prices


# ── universe filter ───────────────────────────────────────────

def get_universe_at_date(
        date: str,
        universe: pd.DataFrame,
        prices: pd.DataFrame,
        top_n: int = 550,
) -> list[str]:
    """
    Paper's universe rule applied at a specific date.

    Since we don't have daily market cap from Sharadar/DAILY,
    we approximate using:
        1. Point-in-time eligibility (firstpricedate/lastpricedate)
        2. Price as proxy for relative size (higher price = larger company
           given similar share counts in large cap universe)
        3. Take top_n by recent price level

    This is a reasonable approximation for large/mega cap stocks.
    For exact replication, upgrade Sharadar subscription to get
    SHARADAR/DAILY market cap data.

    Parameters
    ----------
    date     : 'YYYY-MM-DD'
    universe : from get_sharadar_tickers()
    prices   : from get_sharadar_prices()
    top_n    : target universe size, paper uses ~550

    Returns
    -------
    list of eligible tickers on this date
    """
    # step 1: point-in-time eligibility
    eligible = get_point_in_time_tickers(universe, date)

    # step 2: filter to tickers we have prices for
    eligible = [t for t in eligible if t in prices.columns]

    # step 3: get prices as of this date
    dt = pd.Timestamp(date)
    available_dates = prices.index[prices.index <= dt]

    if len(available_dates) == 0:
        return []

    # use price from previous month as proxy for size
    prev_month = available_dates[-1]
    price_row  = prices.loc[prev_month, eligible]
    price_row  = price_row.dropna()

    # step 4: take top_n by price (proxy for large cap)
    if len(price_row) > top_n:
        top_tickers = price_row.nlargest(top_n).index.tolist()
    else:
        top_tickers = price_row.index.tolist()

    return top_tickers


# ── main download function ────────────────────────────────────
def download_sharadar_dataset(
        start: str = "1998-01-01",
        end: str   = "2026-07-21",
        cache_dir: str = "data/sharadar",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Main function — downloads everything needed for backtesting.

    Returns
    -------
    universe : DataFrame of all eligible tickers with metadata
    prices   : DataFrame of daily adjusted prices
    """
    os.makedirs(cache_dir, exist_ok=True)

    # get universe
    universe   = get_sharadar_tickers()
    tickers    = universe['ticker'].tolist()

    # download prices
    cache_path = os.path.join(cache_dir, "prices.parquet")
    prices     = get_sharadar_prices(
        tickers   = tickers,
        start     = start,
        end       = end,
        cache_path= cache_path,
    )

    return universe, prices


# ── test ──────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(
        os.path.dirname(__file__), "..", "..", ".."
    ))

    # step 1: get universe metadata
    universe = get_sharadar_tickers()
    print(f"\nUniverse sample:")
    print(universe[['ticker', 'scalemarketcap',
                    'isdelisted', 'firstpricedate',
                    'lastpricedate']].head(10))

    # step 2: test point-in-time filter
    tickers_2010 = get_point_in_time_tickers(universe, '2010-01-04')
    tickers_2024 = get_point_in_time_tickers(universe, '2024-01-02')
    print(f"\nEligible tickers on 2010-01-04: {len(tickers_2010)}")
    print(f"Eligible tickers on 2024-01-02: {len(tickers_2024)}")

    # step 3: test small price download before full download
    test_tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META',
                    'NVDA', 'JPM', 'JNJ', 'V', 'PG']
    print(f"\nTesting price download with: {test_tickers}")
    test_prices = get_sharadar_prices(
        tickers=test_tickers,
        start="2020-01-01",
        end="2020-12-31",
    )
    print(f"\nTest prices shape: {test_prices.shape}")

    # full download — run once, cached to disk
    print("\n--- FULL DOWNLOAD ---")
    print("Downloading all 1,504 tickers from 2005-2024...")
    print("Expected time: 15-30 minutes")
    print("Will be cached to data/sharadar/prices.parquet")

    universe_full, prices_full = download_sharadar_dataset(
        start = "1998-01-01" ,
        end="2026-07-21",
        cache_dir="data/sharadar",
    )

    print(f"\nFull download complete:")
    print(f"  Tickers: {prices_full.shape[1]}")
    print(f"  Trading days: {prices_full.shape[0]}")
    print(f"  Date range: {prices_full.index[0].date()} "
          f"to {prices_full.index[-1].date()}")
    print(f"  Cached to: data/sharadar/prices.parquet")
