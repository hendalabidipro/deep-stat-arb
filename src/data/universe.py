from __future__ import annotations

from io import StringIO
import pandas as pd
import requests


def get_sp500_tickers() -> list[str]:
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {
        "User-Agent": "Mozilla/5.0"
    }


    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()

    tables = pd.read_html(StringIO(response.text))
    tickers = tables[0]["Symbol"].tolist()
    tickers = [ticker.replace(".", "-") for ticker in tickers]

    return tickers


if __name__ == "__main__":
    tickers = get_sp500_tickers()
    print(f"Got {len(tickers)} tickers")
    print("First 10:", tickers[:10])