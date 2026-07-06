"""
Ornstein-Uhlenbeck + Threshold trading strategy.
This is the parametric benchmark model from Section II.D.A and Appendix B.B of Guijarro-Ordonez,Pelger & Zanotti (2022)
For each residual time series we:
1-Fit an AR(1) model on a rolling lookback window(L=30 days)
2- Convert AR(1) parameters to OU parameters
3-Compute an s-score (standard deviation from mean)
4- Trade when s-score exceeds threshold
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from tqdm import tqdm

def fit_ou_params(x:np.ndarray):
    """

    AR(1): x[t+1] = a + b*x[t] + error
    OU parameters recovered from AR(1):
        mu    = a / (1 - b)        long-run mean
        kappa = -log(b)            mean reversion speed
        sigma_eq = std(error) / sqrt(1 - b^2)   equilibrium std

    Returns (mu, kappa, sigma_eq, r_squared)
    Returns None if fit fails or process is not mean-reverting (b >= 1)

    """

    if len(x) < 10:
        #TODO why choose 10 here
        return None
    #set up AR(1) regression: y = a+b*x_lagged
    x_lagged=x[:-1]
    y=x[1:]

    #OLS manually (same as we did in residuals.py)
    X= np.column_stack([np.ones(len(x_lagged)),x_lagged])
    try:
        beta,_,_,_ = np.linalg.lstsq(X,y,rcond=None)
    except np.linalg.LinAlgError:
        return None
    a, b = beta[0],beta[1]

    #OU process requires b in (0,1) - mean reverting

    if b <=0 or b>=1:
        return None
    #recover OU parameters
    mu = a/(1-b)
    kappa=-np.log(b)

    #residuals of the AR(1) fit
    errors = y  -(a + b * x_lagged)
    sigma_errors = np.std(errors)

    #equilibrium standard deviation  of the OU process
    sigma_eq = sigma_errors/np.sqrt(1-b**2)

    if sigma_eq <= 0 :
        return None

    #R-squared:how well does the AR(1) fit the data
    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 -ss_res / ss_tot if ss_tot > 0 else 0
    return mu, kappa, sigma_eq, r2

def compute_signals(residuals:pd.DataFrame,lookback:int=30,threshold:float=1.25,r2_min:float=0.25) -> pd.DataFrame:
    """
    Computes OU s-scores for each stock on each day using a rolling lookback window of cumulative residuals
    :param residuals:  DataFrame of residuals of shape (T,N)
    :param lookback: int Rolling window to fit OU model .We use L=30
    :param threshold: float Trade when abs(s_score) > threshold we use 1.25
    :param r2_min: float Min R-squared to trust the OU fit . we use 0.25
    :return: signals:DataFrame of shape (T,N)
    Values are ,-1 (sell), 0 (hold), +1 (buy)
    """
    T,N = residuals.shape
    tickers=residuals.columns

    # cumulative residuals = residual "price" process
    # this is the Int() operation from the paper Section II.D
    cum_resid=residuals.cumsum()

    ret_vals=cum_resid.values
    signal_array=np.zeros((T,N))

    for t in tqdm(range(lookback,T),desc="OU signals"):
        for n in range(N):
            #extract the lookback window of cumulative residuals
            x=ret_vals[t-lookback:t,n]

            #skip if too many NaNs
            if np.sum(~np.isnan(x)) < lookback // 2:
                continue
            #fill NaNs with forward fill for the OU fit
            x=pd.Series(x).ffill().bfill().values

            # fit OU model
            params = fit_ou_params(x)
            if params is None:
                continue

            mu, kappa, sigma_eq, r2 = params

            #skip if R-squared too low - unreliable fit
            if r2 < r2_min :
                continue
            #s-score:how many std devs is current value from mean
            x_current = x[-1]
            s_score = (x_current - mu) / sigma_eq

            #trading rule
            if s_score > threshold:
                signal_array[t,n]=-1 #sell : short :too high, will revert down
            elif s_score < -threshold:
                signal_array[t,n]=1 #buy:too low , will revert up
    signals=pd.DataFrame(signal_array, index=residuals.index,columns=tickers)
    return signals

def compute_portfolio_returns(signals:pd.DataFrame,residuals:pd.DataFrame) -> pd.Series:
    """ Converts signals into portfolio returns.
    Each day : normalize signal weights so abs(weights) sum to 1
    Then multiply by next_day residual returns.

    Returns a daily portfolio return series
    """
    #shift signals by 1: signal on day t uses residual on day t+1
    #(we decide today, earn tomorrow)
    weights= signals.shift(1)

    #normalize : divide by sum of absolute weights each day
    row_sums = weights.abs().sum(axis=1)
    row_sums[row_sums == 0] = 1 #avoid division by zero on days with no signal
    weights=weights.div(row_sums,axis=0)

    #portfolio return = sum of (weight * residual return) each day
    port_returns=(weights * residuals).sum(axis=1)
    return port_returns


def compute_returns(returns:pd.Series) -> dict:
    """
    Computes annualized Sharpe ratio,mean return, and volatility.
    We use 252 trading days per year
    """
    mean = returns.mean() * 252
    vol = returns.std() * np.sqrt(252)
    sharpe=mean/vol if vol > 0 else 0
    return {"mean":mean,"volatility":vol,"sharpe":sharpe}

if __name__ == '__main__':
    import sys,os
    sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..",".."))
    from src.data.universe import get_sp500_tickers
    from src.data.prices import get_prices,get_returns
    from src.data.famafrench import get_ff_factors,get_risk_free_rate
    from src.factors.residuals import compute_residuals

    #load data
    tickers=get_sp500_tickers()
    prices=get_prices(tickers,start="2015-01-01",end="2017-12-31")
    raw_returns=get_returns(prices)

    rf=get_risk_free_rate("2015-01-01","2017-12-31")
    rf.index = rf.index.to_timestamp()
    common = raw_returns.index.intersection(rf.index)
    excess_returns = raw_returns.loc[common].subtract(rf.loc[common], axis=0)

    factors = get_ff_factors("2015-01-01","2017-12-31",model="5factor")
    factors.index = factors.index.to_timestamp()
    factors = factors[["Mkt-RF","SMB","HML","RMW","CMA"]]

    #compute residuals
    residuals= compute_residuals(excess_returns,factors, window=60)

    #compute signals and portfolio returns
    signals=compute_signals(residuals,lookback=30,threshold=1.25,r2_min=0.25)
    port_returns=compute_portfolio_returns(signals,residuals)

    #drop the first 30 days ( no signal yet)
    port_returns=port_returns[30:]

    #performance
    metrics=compute_returns(port_returns)
    print(f"\n--- OU + Threshold Strategy ---")
    print(f"Annualized Mean Return : {metrics['mean']: .2%}")
    print(f"Annualized Volatility : {metrics['volatility']:.2%}")
    print(f"Annualized Sharpe Ratio: {metrics['sharpe']:.2f}")