"""Pydantic inputs for the forecast-quality grader.

MarketContext captures the runtime-fetchable market-wide features the grader
needs beyond what's already in Forecast.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class MarketContext(BaseModel):
    """Market-wide state at forecast time, computed by the critic from upstream data.

    All fields are PAST-ONLY at time t. Trailing calibration uses strictly
    pre-t forecasts for this ticker.
    """

    vix_level: float = Field(..., ge=0.0, description="Current VIX close")
    vix_change_5d: float = Field(..., description="VIX 5-day change (points)")
    spy_realized_vol_20d: float = Field(..., ge=0.0)
    ticker_realized_vol_20d: float = Field(..., ge=0.0)
    trend_strength: float = Field(..., ge=0.0, description="|50d MA slope| / price")
    trailing_cal_hit_rate_20: float = Field(..., ge=0.0, le=1.0)
    trailing_cal_hit_rate_spy_20: float = Field(..., ge=0.0, le=1.0)
