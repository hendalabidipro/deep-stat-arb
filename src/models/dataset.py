"""
Builds sliding window datasets from residuals for model training
Each sample is a (window,target) pair
    window: last L cumulative residuals for one stock (input to model)
    target:next day residual return for that stock (used in sharpe loss)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.factors import residuals


class ResidualWindowDataset(Dataset):
    """
    PyTorch Dataset that produces sliding windows of cumulative residuals

    For each stock n and each day t (where t >: lookback):
        x = cumulative residuals[t-lookback:t]  shape(lookback,)
        y = residual_return[t]
    Parameters
    ----------
    residuals:DataFrame shape(T,N)
        Daily residual returns from compute_residuals()
    lookback: int
        Window size L. Paper uses 30
    """

    def __init__(self, residuals: pd.DataFrame, lookback: int = 30):
        self.lookback = lookback

        #cumulative sum = residual "price" process (Int() in the paper)
        cum_resid = residuals.cumsum()

        self.cum_vals=cum_resid.values.astype((np.float32)) #shape(T,N)
        self.ret_vals=residuals.values.astype(np.float32) #shape(T,N)

        T,N = self.cum_vals.shape
        self.T = T
        self.N = N

        #build index of valid (t,n) pairs
        # valid means: t>= lookback AND neither window nor target has NaN
        self.samples=[]
        for t in range(lookback,T):
            for n in range(N):
                window=self.cum_vals[t-lookback:t,n]
                target=self.ret_vals[t,n]
                if np.isnan(window).any() or np.isnan(target):
                    continue
                self.samples.append((t,n))
        print(f"Dataset: {len(self.samples): ,} valid (day,stock) samples" 
              f"from {T} days x in {N} stocks")

    def __len__(self) :
        return len(self.samples)

    def __getitem__(self, idx):
        t,n=self.samples[idx]
        window=self.cum_vals[t-self.lookback:t,n]
        target=self.ret_vals[t,n]
        return (
            torch.tensor(window),
            torch.tensor(target),
            t,
            n,
        )

if __name__ == "__main__":
    import sys,os
    sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..",".."))

    from src.data.universe import get_sp500_tickers
    from src.data.prices import get_prices,get_returns
    from src.data.famafrench import get_ff_factors,get_risk_free_rate
    from src.factors.residuals import compute_residuals

    tickers=get_sp500_tickers()
    prices=get_prices(tickers,start="2013-01-01",end="2016-12-31")
    raw_returns=get_returns(prices)


    rf=get_risk_free_rate("2013-01-01","2016-12-31")
    rf.index = rf.index.to_timestamp()
    common = raw_returns.index.intersection(rf.index)
    excess_returns = raw_returns.loc[common].subtract(rf.loc[common],axis=0)

    factors = get_ff_factors("2013-01-01", "2016-12-31", model="5factor")
    factors.index = factors.index.to_timestamp()
    factors = factors[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]]

    residuals = compute_residuals(excess_returns, factors, window=60)

    dataset = ResidualWindowDataset(residuals, lookback=30)
    window, target, t, n = dataset[0]
    print(f"\nFirst sample:")
    print(f"  window shape : {window.shape}")
    print(f"  window values: {window[:5]}...")
    print(f"  target       : {target:.6f}")