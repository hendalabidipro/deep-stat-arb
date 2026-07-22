"""
IBKR connection manager for paper trading

Paper account : DUQ183292
Paper port : 7497
NEVER use port 7496 (live trading) until explicitly ready.

TWS must be running and logged into paper account before this script executes.

"""
from __future__ import annotations
from ib_insync import IB,util
import pandas as pd


def connect_ibkr(
        port: int = 7497,
        client_id:int=1,
        timeout:int = 15,):
    """
    Connects to TWS paper trading account.
    Returns connected IB instance.
    """
    ib=IB()
    print(f"CConnecting to TWS paper tarding on port {port}")
    ib.connect(host="127.0.0.1", port=port,clientId=client_id,timeout=timeout)
    if ib.isConnected():
        account=ib.managedAccounts()[0]
        print(f"Connected - Account:{account}")
        #safety check - make sure we're on paper account
        if not account.startswith('DU'):
            raise ValueError(f"Expected paper account(DU...) but got {account}."
                             f"Are you logged into paper trading mode in TWS?")
        return ib
    else:
        raise ConnectionError("Could not connect to TWS. \n"
                              "1. Make sure TWS is open \n"
                              "2 Logged into paper trading \n "
                              "3. API enabled on port 7497 \n")
def get_account_value(ib:IB) -> dict:
    """
    Returns key account metrics for daily tracking
    """
    summary = ib.accountSummary()
    result = {}
    tags = [
        "NetLiquidation",
        "TotalCashValue",
        "GrossPositionValue",
        "UnrealizedPnL",
        "RealizedPnL",
        "MaintMarginReq",
    ]
    for item in summary:
        if item.tag in tags:
            try:
                result[item.tag] = float(item.value)
            except ValueError:
                pass
    return result

def get_current_positions(ib:IB) -> pd.DataFrame:
    """
    Returns current open positions as DataFrame.
    Columns:symbol,position,avg_cost,market_value
    """
    positions = ib.positions()
    if not positions:
        return pd.DataFrame(columns=["symbol", "position", "avg_cost", "market_value"])
    rows=[]
    for pos in positions:
        rows.append({
            "symbol": pos.contract.symbol,
            "position": pos.position,
            "avg_cost":pos.avgCost,
            "market_value":pos.position * pos.avgCost,
        })
    return pd.DataFrame(rows).set_index("symbol")

def disconnect_ibkr(ib:IB):
    ib.disconnect()
    print("Disconnected from IBKR TWS")

if __name__ == "__main__":
    util.startLoop()
    ib = connect_ibkr(port=7497)

    print("\nAccount summary:")
    summary = get_account_value(ib)
    for k, v in summary.items():
        print(f"  {k}: ${v:,.2f}")

    print("\nCurrent positions:")
    pos = get_current_positions(ib)
    print("  None yet — paper account just created" if pos.empty else pos)

    disconnect_ibkr(ib)