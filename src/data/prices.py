"""
Downloads daily adjusted prices and computes returns via yfinance
KNOWN LIMITATION:yfinance adjusted prices can have errors for older dates.
Norgate will replace this in part 3
"""
from __future__ import annotations
import pandas as pd
import yfinance as yf
from tqdm import tqdm


def get_prices(tickers:list[str],start:str,end:str) -> pd.DataFrame:
    """
    Downloads daily adjusted close prices for all tickers
    Returns a DataFrame where
    -rows are dates
    -columns are tickers
    -values are adjusted closing prices
    Tickers with no data at all are dropped silently
    """
    print(f"Downloading prices for {len(tickers)} tickers ...")

    raw = yf.download(tickers,start=start,end=end,auto_adjust=True,progress=True) # gives us adjusted prices directly
    #raw has multi-level columns(field,ticker)
    #we only want the "Close" field
    prices=raw["Close"]

    #drop tickers where we got no data at all
    prices=prices.dropna(axis=1,how="all")

    print(f"Got prices for {prices.shape[1]} tickers,"
          f"{prices.shape[0]} trading days")
    return prices

def get_returns(prices:pd.DataFrame) -> pd.DataFrame:
    """
    Computes daily simple returns from adjusted prices
    Return on day t=(price_t - price_t-1)/price_t-1
    First row is NaN (no previous day) and is dropped
    """
    returns = prices.pct_change().dropna(how="all")
    return returns

if __name__=="__main__":

    from universe import get_sp500_tickers
    tickers=get_sp500_tickers()
    #test on a short window first - don't download 20 years yet
    prices=get_prices(tickers,start="2020-01-01",end="2020-12-31")
    returns=get_returns(prices)

    print(f"\nPrices sample:")
    print(prices.iloc[:3,:5])
    print(f"\nReturns sample:")
    print(returns.iloc[:3,:5])
    print(f"\nReturns shape:{returns.shape}")