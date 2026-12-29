"""Walk-forward TFT inference across 2023-02-01..2026-10-01 for 5 tickers.

Runs CPU-only. Produces (forecast, actual, label) rows in parquet for the
meta-predictor to train on.

Usage:
    uv run python scripts/generate_tft_forecasts.py
"""
from __future__ import annotations

import logging
from datetime import timedelta
from pathlib import Path

import pandas as pd

from forecast.model.predict import load_artifacts, predict_one

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("walk_forward")

TICKERS = ["AAPL", "MSFT", "SPY", "TSLA", "BTC-USD"]
INFERENCE_START = pd.Timestamp("2023-02-01")
INFERENCE_END = pd.Timestamp("2026-10-01")
HORIZON_HOURS = 4
CKPT = Path("models/tft_meta_v1.ckpt")
DATASET_PT = Path("models/tft_meta_v1_dataset.pt")
OUT_PATH = Path("data/tft_forecasts.parquet")


def main() -> None:
    if not CKPT.exists() or not DATASET_PT.exists():
        log.error("missing ckpt or dataset at %s / %s — run scripts/train_tft_for_meta.py first", CKPT, DATASET_PT)
        raise SystemExit(2)
    model, train_ds = load_artifacts(CKPT, DATASET_PT)
    rows = []
    for ticker in TICKERS:
        prices = pd.read_parquet(f"data/ohlcv/{ticker}.parquet")
        prices.index = pd.to_datetime(prices.index)
        prices = prices.loc[(prices.index >= INFERENCE_START - timedelta(days=100)) & (prices.index < INFERENCE_END)]
        dates = prices.index[prices.index >= INFERENCE_START]
        log.info("ticker=%s inference dates=%d", ticker, len(dates))

        for t in dates:
            hist = prices.loc[prices.index <= t].reset_index()
            hist = hist.rename(columns={hist.columns[0]: "date"})
            hist["ticker"] = ticker
            try:
                fc = predict_one(model, train_ds, hist, ticker=ticker, horizon_hours=HORIZON_HOURS)
            except Exception as e:
                log.warning("skip %s %s: %s", ticker, t.date(), e)
                continue

            # The horizon is 4 HOURS but we have DAILY bars — treat the next
            # daily close as the realized outcome. Documented approximation
            # (spec §4.1 — real-world intraday data unavailable on free tier).
            future = prices.loc[prices.index > t]
            if future.empty:
                continue
            actual = float(future["Close"].iloc[0])
            label = int(fc.confidence_low <= actual <= fc.confidence_high)

            last_close = float(hist["Close"].iloc[-1])
            interval_width_rel = (fc.confidence_high - fc.confidence_low) / max(fc.predicted_price, 1e-9)
            point_vs_last_rel = (fc.predicted_price - last_close) / max(last_close, 1e-9)

            # Attention features — TFT's interpret_output gives per-variable
            # importance (normalized to sum to 1 in predict.py). attn_top is
            # the max encoder-variable importance; attn_sent sums importance
            # across any encoder variable whose name contains 'sentiment'.
            # Both 0 if interpretation failed or the encoder has no vars yet.
            attn = fc.attention_weights or {}
            attn_top = max(attn.values(), default=0.0)
            attn_sent = sum(v for k, v in attn.items() if "sentiment" in k.lower())

            rows.append(
                {
                    "ticker": ticker,
                    "t": t,
                    "p10": fc.confidence_low,
                    "p50": fc.predicted_price,
                    "p90": fc.confidence_high,
                    "actual_price": actual,
                    "label": label,
                    "last_close": last_close,
                    "interval_width_rel": interval_width_rel,
                    "point_vs_last_price_rel": point_vs_last_rel,
                    "attn_top_feature_weight": attn_top,
                    "attn_sentiment_share": attn_sent,
                }
            )

    out = pd.DataFrame(rows)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PATH)
    log.info("wrote %s rows=%d coverage=%.3f", OUT_PATH, len(out), out["label"].mean())


if __name__ == "__main__":
    main()
