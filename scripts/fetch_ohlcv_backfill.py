"""Backfill 7y of daily OHLCV + VIX to local parquet.

Run once before the walk-forward inference step. Writes under ./data/.

Usage:
    uv run python scripts/fetch_ohlcv_backfill.py
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("backfill")

TICKERS = ["AAPL", "MSFT", "SPY", "TSLA", "BTC-USD"]
PERIOD = "7y"
INTERVAL = "1d"
OUT_DIR = Path("data/ohlcv")


def fetch_one(ticker: str, out: Path) -> int:
    df = yf.Ticker(ticker).history(period=PERIOD, interval=INTERVAL, auto_adjust=False)
    if df.empty:
        log.warning("empty frame for %s", ticker)
        return 0
    df.index = df.index.tz_localize(None)
    df.to_parquet(out / f"{ticker}.parquet")
    log.info("wrote %s rows=%d range=%s..%s", ticker, len(df), df.index.min().date(), df.index.max().date())
    return len(df)


def fetch_vix(out_path: Path) -> int:
    df = yf.Ticker("^VIX").history(period=PERIOD, interval=INTERVAL, auto_adjust=False)
    if df.empty:
        raise SystemExit("VIX fetch failed — aborting")
    df.index = df.index.tz_localize(None)
    df["vix_level"] = df["Close"]
    df["vix_change_5d"] = df["Close"].diff(5)
    df[["vix_level", "vix_change_5d"]].to_parquet(out_path)
    log.info("wrote VIX rows=%d", len(df))
    return len(df)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    Path("data").mkdir(exist_ok=True)
    total = sum(fetch_one(t, OUT_DIR) for t in TICKERS)
    total += fetch_vix(Path("data/vix.parquet"))
    log.info("done. total rows across all files=%d", total)


if __name__ == "__main__":
    main()
