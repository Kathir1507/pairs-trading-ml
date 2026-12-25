"""Download dividend-adjusted closes from Yahoo Finance and save them to data/prices.csv.gz.

The stocks were fixed in advance in data/universe.csv: the 200 most traded S&P 500 members over
2013 to early 2018. Ones that Yahoo no longer has are reported, not replaced.
"""
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

DATA = Path(__file__).resolve().parent.parent / "data"


def main():
    universe = pd.read_csv(DATA / "universe.csv")
    raw = yf.download(sorted(set(universe["yahoo"])), start="2013-01-01", end="2026-01-01", auto_adjust=True, progress=False, threads=4)["Close"]
    prices = pd.DataFrame({s: raw[y] for s, y in zip(universe["symbol"], universe["yahoo"]) if y in raw and raw[y].notna().any()})
    prices = prices[prices.notna().mean(axis=1) > 0.5]
    print(f"{prices.shape[1]} of {len(universe)} stocks, {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}, {len(prices)} days")
    print("Not on Yahoo:", " ".join(sorted(set(universe["symbol"]) - set(prices))))
    if prices.shape[1] < 140 or len(prices) < 3200:
        sys.exit("Too little data. Keeping the existing file.")
    prices.index = prices.index.strftime("%Y-%m-%d")
    prices.round(4).to_csv(DATA / "prices.csv.gz", index_label="date", compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    main()
