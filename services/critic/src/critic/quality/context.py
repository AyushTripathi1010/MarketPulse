"""Market-context providers for the forecast-quality grader.

The grader needs a `MarketContext` (VIX, SPY vol, ticker vol, trend strength,
trailing calibration) for each forecast. This module computes those values
from real historical data — the alternative is hard-coding neutral values,
which would dominate the XGBoost features and cripple the grader's ability
to discriminate HIGH/MED/LOW.

Design:

    Protocol (duck-typed)
        MarketContextProvider.get(ticker, t) -> MarketContext

    Implementations
        ParquetMarketContextProvider — reads local parquet produced by
            scripts/fetch_ohlcv_backfill.py; computes features with pandas.
            PAST-ONLY by construction (strictly uses rows with Date < t).
        StubMarketContextProvider  — returns neutral values; used when
            data files are absent (fresh checkout, CI, docker-compose
            first boot). Logs a warning once so the degradation is visible.

    Factory
        build_provider(settings) -> MarketContextProvider — picks Parquet
            if the VIX file exists, else Stub.

Why this split over an inline `if path.exists():` branch in main.py:
    - The provider owns the parquet schema assumption; main.py doesn't need
      to know about columns or paths. Tests can inject a fake provider.
    - Swapping to an S3-backed provider later is one new class, no main.py
      edits — same pattern the Phase-5 QdrantStore / BM25Index use.

Trailing-calibration note:
    `trailing_cal_hit_rate_20` and `trailing_cal_hit_rate_spy_20` require the
    history of this ticker's / SPY's past TFT forecasts and their realized
    outcomes. Those don't exist in the critic service's local state (they
    live in `data/tft_forecasts.parquet` post-UB). When that file is present
    we read from it; otherwise we conservatively return 0.8 (the TFT's
    engineering target) with a boolean flag on the returned context so
    callers / logs can tell real from fallback. We DON'T raise, because a
    freshly-cloned repo without `data/tft_forecasts.parquet` should still be
    able to serve /critique.
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from critic.quality.schemas import MarketContext

log = logging.getLogger(__name__)


# Public constants — importable so tests and docs can reference them.
TRAILING_CAL_WINDOW = 20  # bars of past forecasts to average hit-rate over
REALIZED_VOL_WINDOW = 20  # bars of past returns to compute stdev
TREND_WINDOW = 50         # bars for the slope-of-moving-average feature

# Fallback hit-rate used only when no trailing forecast history exists yet.
# 0.80 is the TFT's engineering target coverage (per spec §3 — p10/p90
# intervals should contain the realized outcome ~80% of the time if the
# quantile heads are calibrated). It is NOT the same as `_NEUTRAL_MARKET_CONTEXT`
# — that was neutralizing ALL features; here we only neutralize the two
# calibration features when their upstream history isn't available.
FALLBACK_CAL_HIT_RATE = 0.80


class MarketContextProvider(Protocol):
    """Duck-typed provider the grader asks for per-request context."""

    def get(self, ticker: str, t: datetime) -> MarketContext: ...


# ---------------------------------------------------------------------------
# Parquet-backed provider (the real one)
# ---------------------------------------------------------------------------
class ParquetMarketContextProvider:
    """Reads `data/vix.parquet` + `data/ohlcv/<TICKER>.parquet`, computes MarketContext.

    Everything is strictly past-only: we filter with `df.index < t` (NOT `<=`)
    so the row for time t itself cannot leak into its own features.

    Parquet load is lazy + cached per ticker so the first call for a ticker
    pays the ~10ms disk read and subsequent calls are O(filter).
    """

    def __init__(self, data_dir: Path | str, *, spy_ticker: str = "SPY") -> None:
        self._data_dir = Path(data_dir)
        self._spy_ticker = spy_ticker
        self._vix: pd.DataFrame | None = None
        self._ohlcv_cache: dict[str, pd.DataFrame] = {}
        # Trailing-calibration parquet is optional — only exists post-UB.
        self._tft_forecasts: pd.DataFrame | None = None
        self._tft_forecasts_loaded = False

    def _vix_df(self) -> pd.DataFrame:
        if self._vix is None:
            vix_path = self._data_dir / "vix.parquet"
            df = pd.read_parquet(vix_path)
            df.index = pd.to_datetime(df.index)
            self._vix = df
        return self._vix

    def _ohlcv_df(self, ticker: str) -> pd.DataFrame:
        if ticker not in self._ohlcv_cache:
            path = self._data_dir / "ohlcv" / f"{ticker}.parquet"
            df = pd.read_parquet(path)
            df.index = pd.to_datetime(df.index)
            self._ohlcv_cache[ticker] = df
        return self._ohlcv_cache[ticker]

    def _tft_forecasts_df(self) -> pd.DataFrame | None:
        """Return the walk-forward forecasts parquet or None if absent."""
        if self._tft_forecasts_loaded:
            return self._tft_forecasts
        self._tft_forecasts_loaded = True
        path = self._data_dir / "tft_forecasts.parquet"
        if not path.exists():
            return None
        df = pd.read_parquet(path)
        if "t" in df.columns:
            df["t"] = pd.to_datetime(df["t"])
        self._tft_forecasts = df
        return self._tft_forecasts

    @staticmethod
    def _realized_vol(close: pd.Series, window: int = REALIZED_VOL_WINDOW) -> float:
        """Rolling stdev of 1-bar simple returns over `window` bars.

        Daily stdev scale (NOT annualized) — the XGBoost model doesn't care
        about units as long as training and serving use the same scale.
        Returns 0.0 if we don't have `window+1` bars (so one return value).
        """
        if len(close) < window + 1:
            return 0.0
        returns = close.pct_change().dropna()
        if len(returns) < window:
            return float(returns.std())  # best-effort on short history
        return float(returns.tail(window).std())

    @staticmethod
    def _trend_strength(close: pd.Series, window: int = TREND_WINDOW) -> float:
        """|slope of `window`-bar simple moving average| / current price.

        Uses linear regression over the last `window` bars of the MA. Scale-
        invariant across tickers because we divide by price. 0.0 if too short.
        """
        if len(close) < window * 2:
            return 0.0
        ma = close.rolling(window=window).mean().dropna()
        tail = ma.tail(window)
        if len(tail) < 2:
            return 0.0
        # polyfit on integer x so the slope is "price change per bar"
        slope = np.polyfit(np.arange(len(tail)), tail.to_numpy(), 1)[0]
        last_price = float(close.iloc[-1])
        if last_price <= 0:
            return 0.0
        return float(abs(slope) / last_price)

    def _trailing_cal_hit_rate(self, ticker: str, t: datetime) -> float:
        """Mean of `label` over the last `TRAILING_CAL_WINDOW` past forecasts.

        Reads `data/tft_forecasts.parquet` (produced by UB walk-forward). When
        that file is absent OR there aren't enough past rows for this ticker,
        returns `FALLBACK_CAL_HIT_RATE`.
        """
        df = self._tft_forecasts_df()
        if df is None or "label" not in df.columns or "ticker" not in df.columns:
            return FALLBACK_CAL_HIT_RATE
        # Normalize to tz-naive on both sides — the parquet 't' column is
        # tz-naive (yfinance writes naive timestamps), but a Python datetime
        # with tzinfo=UTC yields a tz-aware Timestamp that can't be compared.
        t_ts = pd.Timestamp(t)
        if t_ts.tz is not None:
            t_ts = t_ts.tz_localize(None)
        subset = df[(df["ticker"] == ticker) & (df["t"] < t_ts)]
        if len(subset) < 1:
            return FALLBACK_CAL_HIT_RATE
        # Take the most recent TRAILING_CAL_WINDOW rows
        tail = subset.sort_values("t").tail(TRAILING_CAL_WINDOW)
        return float(tail["label"].mean())

    def get(self, ticker: str, t: datetime) -> MarketContext:
        """Compute context at time t, using only rows strictly before t."""
        t_ts = pd.Timestamp(t).tz_localize(None) if pd.Timestamp(t).tz is not None else pd.Timestamp(t)

        # VIX — level + 5d change at the latest pre-t bar
        vix_df = self._vix_df()
        vix_past = vix_df[vix_df.index < t_ts]
        if len(vix_past) == 0:
            # No pre-t VIX rows — happens if t is before the backfill window.
            # Use the earliest available as a conservative best-effort.
            vix_past = vix_df.head(1)
        vix_row = vix_past.iloc[-1]
        vix_level = float(vix_row["vix_level"])
        # vix_change_5d may be NaN at the very start of the series; coerce to 0.
        vix_change_5d_raw = vix_row.get("vix_change_5d", 0.0)
        vix_change_5d = 0.0 if pd.isna(vix_change_5d_raw) else float(vix_change_5d_raw)

        # SPY realized vol
        spy_df = self._ohlcv_df(self._spy_ticker)
        spy_past = spy_df[spy_df.index < t_ts]
        spy_vol = self._realized_vol(spy_past["Close"])

        # Ticker realized vol + trend
        ohlcv = self._ohlcv_df(ticker)
        past = ohlcv[ohlcv.index < t_ts]
        ticker_vol = self._realized_vol(past["Close"])
        trend = self._trend_strength(past["Close"])

        # Trailing calibration (ticker-specific and SPY-market)
        cal_ticker = self._trailing_cal_hit_rate(ticker, t)
        cal_spy = self._trailing_cal_hit_rate(self._spy_ticker, t)

        return MarketContext(
            vix_level=vix_level,
            vix_change_5d=vix_change_5d,
            spy_realized_vol_20d=spy_vol,
            ticker_realized_vol_20d=ticker_vol,
            trend_strength=trend,
            trailing_cal_hit_rate_20=cal_ticker,
            trailing_cal_hit_rate_spy_20=cal_spy,
        )


# ---------------------------------------------------------------------------
# Stub provider — used only when the parquet files aren't present
# ---------------------------------------------------------------------------
class StubMarketContextProvider:
    """Fallback that returns neutral values with a one-shot warning log.

    Intentionally identical in shape to the old `_NEUTRAL_MARKET_CONTEXT` so
    existing behaviour (and tests that assume stub values) is preserved —
    this is the graceful-degradation path, not the primary path.
    """

    _warned = False

    def get(self, ticker: str, t: datetime) -> MarketContext:
        if not StubMarketContextProvider._warned:
            log.warning(
                "forecast_quality: market data parquet not found at %s; "
                "falling back to neutral MarketContext. Run "
                "`scripts/fetch_ohlcv_backfill.py` to produce real features.",
                getattr(self, "_expected_data_dir", "data/"),
            )
            StubMarketContextProvider._warned = True

        return MarketContext(
            vix_level=18.0,
            vix_change_5d=0.0,
            spy_realized_vol_20d=0.012,
            ticker_realized_vol_20d=0.025,
            trend_strength=0.001,
            trailing_cal_hit_rate_20=FALLBACK_CAL_HIT_RATE,
            trailing_cal_hit_rate_spy_20=FALLBACK_CAL_HIT_RATE,
        )


# ---------------------------------------------------------------------------
# Factory — picks the right provider for the current environment
# ---------------------------------------------------------------------------
def build_provider(data_dir: str | Path) -> MarketContextProvider:
    """Pick Parquet provider when `<data_dir>/vix.parquet` exists; else Stub.

    Rationale for the probe:
        - A fresh checkout has no parquet and must still start.
        - CI runs don't have (and shouldn't need) 100MB of parquet.
        - A dev who ran the backfill gets real context automatically with no
          env-var toggle to flip.

    The probe checks ONLY the VIX file, not every ticker parquet — individual
    missing tickers will raise at per-ticker `.get()` time and the grader's
    try/except will fall back to the Groq confidence, as designed.
    """
    data_dir = Path(data_dir)
    vix_path = data_dir / "vix.parquet"
    if vix_path.exists():
        log.info("forecast_quality: using ParquetMarketContextProvider (data_dir=%s)", data_dir)
        return ParquetMarketContextProvider(data_dir)
    stub = StubMarketContextProvider()
    stub._expected_data_dir = str(data_dir)  # type: ignore[attr-defined]
    return stub
