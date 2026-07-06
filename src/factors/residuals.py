"""
Computes rolling-window factor model residuals for each stock.

These residuals are the arbitrage portfolios - the part of each stock's return unexplained by systematic risk factors.
This is Section  II.A of Guijarro-Ordonez,Pleger & Zanotti(2022)

Rolling window logic:
    -At each day t, use the past window days of returns + factors
    -Run OLS regression: stock_return = beta * factors + residual
    -Record the residual for day t(out of sample for that window)
    -Slide the window forward one day and repeat
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from tqdm import tqdm


def compute_residuals(
        returns: pd.DataFrame,
        factors: pd.DataFrame,
        window: int=60,
) -> pd.DataFrame:
    """
    Parameters
    ---------
    returns: pd.DataFrame, shape(T,N)
    Daily excess returns for N stocks over T days.
    Must already be excess returns (return minus RF).
    factors: pd.DataFrame, shape(T,N)
    Daily factor returns(e.g. Mkt-RF, SMB, HML?...)
    Do NOT include RF column here - only the factors themselves.
    window:int
    Number of days to use for rolling regression .Paper uses 60.
    Returns
    -------
    residuals:DataFrame, shape(T - window,N)
    Out of sample residuals. First window days are consumed by the first estimation window so they disappear.
    """

    #align dates - only keep dates present in both
    common_dates = returns.index.intersection(factors.index)
    returns=returns.loc[common_dates]
    factors=factors.loc[common_dates]

    T=len(returns)
    N=returns.shape[1]
    tickers=returns.columns
    factor_names=factors.columns.tolist()

    print(f"Computing residuals: {N} stocks, {T} days, window={window}")
    print(f"Factors used: {factor_names}")


    #pre-allocate output array with NaNs
    resid_array= np.full((T,N), np.nan)

    #convert to numpy for speed
    ret_vals = returns.values
    fac_vals=factors.values

    #add a constant column (intercept) to factors
    ones=np.ones((T,1))
    fac_with_const = np.hstack([ones, fac_vals]) #shape(T,K+1)

    # rolling window OLS
    for t in tqdm(range(window, T), desc="Rolling OLS"):
        # window of data ending at day t-1 (past only, no look-ahead)
        X = fac_with_const[t - window: t]  # shape (window, K+1)
        Y = ret_vals[t - window: t]  # shape (window, N)

        # handle each stock individually to deal with NaN values
        for n in range(N):
            y = Y[:, n]  # returns for stock n in this window

            # skip if too many NaNs in this window
            valid = ~np.isnan(y)
            if valid.sum() < 30:  # need at least 30 valid days
                continue

            # run OLS only on valid (non-NaN) rows
            X_valid = X[valid]
            y_valid = y[valid]

            try:
                beta, _, _, _ = np.linalg.lstsq(X_valid, y_valid, rcond=None)
                x_t = fac_with_const[t]
                if not np.isnan(ret_vals[t, n]):
                    resid_array[t, n] = ret_vals[t, n] - x_t @ beta
            except np.linalg.LinAlgError:
                # if regression fails for this stock/window, leave as NaN
                continue



    #wrap back into a DataFrame with same index/columns as returns
    residuals = pd.DataFrame(resid_array, index=returns.index, columns=tickers)
    residuals = residuals.iloc[window:]

    print(f"Residuals shape:{residuals.shape}")
    print(f"Mean absolute residual: {residuals.abs().mean().mean(): .6f}")
    return residuals

if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",".."))

    from src.data.universe import get_sp500_tickers
    from src.data.prices import get_prices,get_returns
    from src.data.famafrench import  get_ff_factors,get_risk_free_rate

    #load data
    tickers=get_sp500_tickers()
    prices=get_prices(tickers,start="2020-01-01",end="2021-12-31")
    raw_returns=get_returns(prices)

    #compute excess returns : substract daily risk-free rate
    rf= get_risk_free_rate("2020-01-01","2021-12-31")
    rf.index = rf.index.to_timestamp()
    common = raw_returns.index.intersection(rf.index)
    excess_returns = raw_returns.loc[common].subtract(rf.loc[common], axis=0)

    #get 5 factors (no RF column)
    factors=get_ff_factors("2020-01-01","2021-12-31",model="5factor")
    factor_cols=["Mkt-RF","SMB","HML","RMW","CMA"]
    factors=factors[factor_cols]
    factors.index = factors.index.to_timestamp()
    #compute residuals

    residuals = compute_residuals(excess_returns,factors,window=60)

    print("\nResiduals sample (first 3 rows, first 5 stocks):")
    print(residuals.iloc[:3,:5])

