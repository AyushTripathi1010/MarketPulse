"""Pydantic request/response schemas for the orchestrator service."""

from __future__ import annotations

from marketplus_shared.models import Forecast
from pydantic import BaseModel, Field


class RunRequest(BaseModel):
    """Kick off one full forecast → critic → report cycle for a ticker."""

    ticker: str = Field(..., min_length=1, max_length=10, examples=["AAPL"])
    horizon_hours: int = Field(default=4, ge=1, le=24)


class RunResponse(BaseModel):
    """Result of a full graph execution.

    We return the markdown inline in Phase 3 (no S3 yet). Phase 7 will
    write it to S3 and return a pointer.
    """

    ticker: str
    trace_id: str
    report_markdown: str
    drift_detected: bool


class CritiqueOnlyRequest(BaseModel):
    """Grade an existing Forecast without running the full pipeline.

    Used by the api_gateway's /forecast/{ticker} composite endpoint — the
    gateway fetches the forecast, then calls here to get a critique in
    one extra round-trip rather than kicking off a full graph run.
    """

    forecast: Forecast
    recent_news: list[str] = Field(default_factory=list)
    # Optional: ticker's last close at the time of the forecast. Threaded
    # into the critic service so the forecast-quality grader's
    # point_vs_last_price_rel feature carries a real value instead of NaN.
    last_close: float | None = None
