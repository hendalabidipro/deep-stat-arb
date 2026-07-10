"""
Produces a clean performance summary table comparing all three models.

Run this after training is complete to see the full comparison
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def compute_metrics(daily_returns: np.ndarray, label:str) -> dict:
    """
    Computes annualized performance metrics from daily returns

    daily_returns:np.ndarray
        Array of daily portfolio returns
    label: str
        Model name for display
    Returns
    -------
    dict with keys:model,mean,volatility,sharpe
    """
    mean = daily_returns.mean() * 252
    vol = daily_returns.std() * np.sqrt(252)
    sharpe = mean/vol if vol > 0 else 0.0

    return {"Model": label,
            "Ann. Mean Return":f"{mean:.2f}",
            "Ann. Volatility":f"{vol:.2f}",
            "Ann. Sharpe":f"{sharpe:.2f}",
            "% Positive Days": f"{(daily_returns > 0).mean():1%}",
            "N Days":len(daily_returns),
            }

def print_report(results:list[dict], train_period:str,test_period:str) :
    """
    Prints a formatted comparison table

    Parameters:
    ----------
    results: list of dicts from compute_metrics()
    train_period: string describing training period
    test_period: string describing test period
    """
    df = pd.DataFrame(results).set_index("Model")
    print("\n"+ "=" * 65)
    print("DEEP LEARNING STATISTICAL ARBITRAGE - PERFORMANCE REPORT")
