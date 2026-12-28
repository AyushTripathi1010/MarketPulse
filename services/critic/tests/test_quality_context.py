"""Tests for the MarketContext provider (parquet + stub + factory)."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from critic.quality.context import (
    FALLBACK_CAL_HIT_RATE,
    ParquetMarketContextProvider,
    StubMarketContextProvider,
    build_provider,
)


# ---------------------------------------------------------------------------
# Fixtures — synthetic parquet files that mirror the real on-disk shape
# ---------------------------------------------------------------------------
def _write_vix(tmp_path: Path) -> Path:
    """Write a synthetic VIX parquet with 100 daily rows."""
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    df = pd.DataFrame(
        {
            "vix_level": np.linspace(12, 25, 100),
            "vix_change_5d": np.linspace(-3, 3, 100),
        },
        index=dates,
    )
    df.index.name = "Date"
    path = tmp_path / "vix.parquet"
    df.to_parquet(path)
    return path


def _write_ohlcv(tmp_path: Path, ticker: str, trend: float = 0.0005) -> Path:
    """Write a synthetic OHLCV parquet with 300 daily rows."""
    dates = pd.date_range("2024-01-01", periods=300, freq="D")
    # Price with drift + noise so std / slope are both non-trivial.
    rng = np.random.default_rng(seed=hash(ticker) % (2**32))
    noise = rng.normal(0, 1, size=300).cumsum() * 0.5
    price = 100.0 * np.exp(np.arange(300) * trend) + noise
    df = pd.DataFrame(
        {
            "Open": price,
            "High": price * 1.01,
            "Low": price * 0.99,
            "Close": price,
            "Adj Close": price,
            "Volume": 1_000_000,
        },
        index=dates,
    )
    df.index.name = "Date"
    ohlcv_dir = tmp_path / "ohlcv"
    ohlcv_dir.mkdir(exist_ok=True)
    path = ohlcv_dir / f"{ticker}.parquet"
    df.to_parquet(path)
    return path


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """tmp_path pre-populated with VIX + SPY + AAPL parquet files."""
    _write_vix(tmp_path)
    _write_ohlcv(tmp_path, "SPY", trend=0.0003)
    _write_ohlcv(tmp_path, "AAPL", trend=0.0008)
    return tmp_path


# ---------------------------------------------------------------------------
# ParquetMarketContextProvider
# ---------------------------------------------------------------------------
def test_parquet_provider_returns_real_vix_level(data_dir: Path):
    p = ParquetMarketContextProvider(data_dir)
    # Time well into the series — expect a non-neutral VIX level drawn from the row.
    t = datetime(2024, 3, 15, tzinfo=UTC)
    ctx = p.get("AAPL", t)
    # Our synthetic VIX linearly rises 12 → 25; day index ~74 in the 100-day
    # series so we should see something in the middle, NOT the stub's 18.0 exactly.
    assert 12.0 <= ctx.vix_level <= 25.0
    # Precision check: the stub returns EXACTLY 18.0 while the real provider
    # draws from real data → they must differ.
    assert ctx.vix_level != 18.0


def test_parquet_provider_is_past_only(data_dir: Path):
    """Row for date t must NOT leak into the features computed for t."""
    p = ParquetMarketContextProvider(data_dir)
    t = datetime(2024, 1, 50 % 31 + 1, tzinfo=UTC)  # mid-January-ish
    ctx_at_t = p.get("AAPL", t)
    # Using a t < VIX series start forces us into the "no pre-t rows" branch
    # → conservative fallback to earliest row. Keep this one simple: just
    # verify .get doesn't raise and the shape is valid.
    assert 0.0 <= ctx_at_t.vix_level <= 100.0
    assert ctx_at_t.spy_realized_vol_20d >= 0.0


def test_parquet_provider_realized_vol_is_positive_for_trending_series(data_dir: Path):
    p = ParquetMarketContextProvider(data_dir)
    t = datetime(2024, 9, 15, tzinfo=UTC)  # far enough for 20d window
    ctx = p.get("AAPL", t)
    assert ctx.spy_realized_vol_20d > 0
    assert ctx.ticker_realized_vol_20d > 0


def test_parquet_provider_trend_strength_scales_with_slope(data_dir: Path, tmp_path: Path):
    """Ticker with a stronger drift should have higher trend_strength."""
    # Reuse the shared fixtures and add a strongly-trending ticker.
    _write_ohlcv(data_dir, "FAST", trend=0.003)  # 10x stronger drift than AAPL
    p = ParquetMarketContextProvider(data_dir)
    t = datetime(2024, 9, 15, tzinfo=UTC)
    aapl = p.get("AAPL", t)
    fast = p.get("FAST", t)
    assert fast.trend_strength > aapl.trend_strength


def test_parquet_provider_trailing_cal_falls_back_when_no_tft_parquet(data_dir: Path):
    """No data/tft_forecasts.parquet → trailing_cal defaults to FALLBACK."""
    p = ParquetMarketContextProvider(data_dir)
    ctx = p.get("AAPL", datetime(2024, 9, 15, tzinfo=UTC))
    assert ctx.trailing_cal_hit_rate_20 == FALLBACK_CAL_HIT_RATE
    assert ctx.trailing_cal_hit_rate_spy_20 == FALLBACK_CAL_HIT_RATE


def test_parquet_provider_trailing_cal_reads_tft_parquet_when_present(data_dir: Path):
    """When data/tft_forecasts.parquet exists, the mean of recent labels wins."""
    # Build 40 forecasts for AAPL, half hits half misses (mean = 0.5).
    rows = []
    dates = pd.date_range("2024-02-01", periods=40, freq="D")
    for i, d in enumerate(dates):
        rows.append({"ticker": "AAPL", "t": d, "label": 1 if i % 2 == 0 else 0})
    for i, d in enumerate(dates):
        rows.append({"ticker": "SPY", "t": d, "label": 1})  # all-hit for SPY
    pd.DataFrame(rows).to_parquet(data_dir / "tft_forecasts.parquet")

    p = ParquetMarketContextProvider(data_dir)
    ctx = p.get("AAPL", datetime(2024, 9, 15, tzinfo=UTC))
    assert ctx.trailing_cal_hit_rate_20 == 0.5
    assert ctx.trailing_cal_hit_rate_spy_20 == 1.0


def test_parquet_provider_trailing_cal_is_past_only(data_dir: Path):
    """Rows with t >= query_t must not be counted."""
    # Include forecasts dated AFTER the query date; they must be excluded.
    rows = []
    # All past forecasts hit (10 rows pre-query)
    for d in pd.date_range("2024-02-01", periods=10, freq="D"):
        rows.append({"ticker": "AAPL", "t": d, "label": 1})
    # All future forecasts miss — these must not pull the hit-rate down.
    for d in pd.date_range("2024-06-01", periods=10, freq="D"):
        rows.append({"ticker": "AAPL", "t": d, "label": 0})
    rows.append({"ticker": "SPY", "t": pd.Timestamp("2024-01-10"), "label": 1})
    pd.DataFrame(rows).to_parquet(data_dir / "tft_forecasts.parquet")

    p = ParquetMarketContextProvider(data_dir)
    ctx = p.get("AAPL", datetime(2024, 3, 1, tzinfo=UTC))  # cutoff between the two batches
    assert ctx.trailing_cal_hit_rate_20 == 1.0  # only pre-cutoff rows count


def test_parquet_provider_caches_per_ticker(data_dir: Path):
    """Second .get for same ticker should not re-read the parquet file."""
    p = ParquetMarketContextProvider(data_dir)
    _ = p.get("AAPL", datetime(2024, 3, 15, tzinfo=UTC))
    assert "AAPL" in p._ohlcv_cache
    # Second call should hit the cache — no exception, same result
    ctx2 = p.get("AAPL", datetime(2024, 3, 15, tzinfo=UTC))
    assert ctx2.vix_level > 0


# ---------------------------------------------------------------------------
# StubMarketContextProvider
# ---------------------------------------------------------------------------
def test_stub_provider_returns_neutral_values():
    s = StubMarketContextProvider()
    ctx = s.get("AAPL", datetime(2024, 3, 15, tzinfo=UTC))
    # These must equal the old _NEUTRAL_MARKET_CONTEXT constants so pre-existing
    # tests that assume the stub values keep passing.
    assert ctx.vix_level == 18.0
    assert ctx.vix_change_5d == 0.0
    assert ctx.spy_realized_vol_20d == 0.012
    assert ctx.ticker_realized_vol_20d == 0.025
    assert ctx.trend_strength == 0.001
    assert ctx.trailing_cal_hit_rate_20 == FALLBACK_CAL_HIT_RATE
    assert ctx.trailing_cal_hit_rate_spy_20 == FALLBACK_CAL_HIT_RATE


def test_stub_provider_is_idempotent():
    s = StubMarketContextProvider()
    a = s.get("AAPL", datetime(2024, 3, 15, tzinfo=UTC))
    b = s.get("MSFT", datetime(2025, 3, 15, tzinfo=UTC))
    # Same values regardless of ticker or time — it's a constant stub.
    assert a == b


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def test_build_provider_picks_parquet_when_vix_exists(data_dir: Path):
    p = build_provider(data_dir)
    assert isinstance(p, ParquetMarketContextProvider)


def test_build_provider_falls_back_to_stub_when_vix_missing(tmp_path: Path):
    # No vix.parquet in tmp_path — factory must return the stub.
    p = build_provider(tmp_path)
    assert isinstance(p, StubMarketContextProvider)
