"""One-shot TFT training on 2020-01-01..2023-01-01 window for 5 tickers.

Designed for Colab T4 (~30 min). Run once; produces the checkpoint that
the walk-forward inference script consumes.

Usage (Colab):
    !git clone <repo> && cd <repo> && pip install uv && uv sync --package marketplus-forecast
    !uv run python scripts/train_tft_for_meta.py
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from forecast.data.loader import to_training_frame
from forecast.model.train import train

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train_tft_meta")

TICKERS = ["AAPL", "MSFT", "SPY", "TSLA", "BTC-USD"]
TRAIN_START = "2020-01-01"
TRAIN_END = "2023-01-01"
OUT_DIR = Path("models")


def load_training_frame() -> pd.DataFrame:
    frames = []
    for t in TICKERS:
        df = pd.read_parquet(f"data/ohlcv/{t}.parquet")
        df = df.loc[(df.index >= TRAIN_START) & (df.index < TRAIN_END)]
        df["ticker"] = t
        df = df.reset_index().rename(columns={"index": "date", "Date": "date"})
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    log.info("training frame rows=%d tickers=%s", len(out), out["ticker"].unique().tolist())
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_training_frame()
    result = train(
        frame,
        output_dir=OUT_DIR,
        max_epochs=20,
        batch_size=64,
    )
    log.info("done ckpt=%s val_loss=%.4f epochs=%d", result.best_checkpoint, result.best_val_loss, result.n_epochs_actually_trained)
    # rename to stable name
    stable = OUT_DIR / "tft_meta_v1.ckpt"
    Path(result.best_checkpoint).rename(stable)
    log.info("renamed ckpt → %s", stable)


if __name__ == "__main__":
    main()
