"""Pydantic schemas for the api_gateway service.

The gateway re-uses shared models for most responses. Anything that's purely
about the public API contract lives here.
"""

from __future__ import annotations

from datetime import datetime

from marketplus_shared.models import Critique, Forecast
from pydantic import BaseModel, Field


class LatestForecastRequest(BaseModel):
    """Query for the most recent forecast for a given ticker."""

    ticker: str = Field(..., min_length=1, max_length=10, examples=["AAPL"])


class LatestForecastResponse(BaseModel):
    """Combined forecast + critique payload the dashboard renders.

    Bundled here because the frontend always wants BOTH on the home/detail
    pages, and a single round-trip is cheaper than two. The api_gateway
    fans out to forecast + critic in parallel server-side.
    """

    ticker: str
    fetched_at: datetime
    forecast: Forecast | None  # None on degraded path
    critique: Critique | None


class ReportSummary(BaseModel):
    """One row in the /reports listing.

    Keeps the listing payload small — just enough to render a card on the
    /reports page. The actual markdown body is fetched on click via a
    separate GET /reports/body?s3_key=... call.
    """

    ticker: str
    generated_at: datetime
    s3_key: str
    trace_id: str
    confidence: str


class ReportBody(BaseModel):
    """Full markdown body of one intelligence brief.

    `markdown` is the raw body the Report Agent wrote to S3, rendered by
    the frontend. `s3_key` echoes the request path so the client can
    confirm it fetched what it asked for.
    """

    s3_key: str
    ticker: str
    generated_at: datetime | None = None
    markdown: str


class TraceUrlResponse(BaseModel):
    """The Langfuse public URL for an iframe embed.

    We deliberately DON'T proxy the Langfuse UI through ourselves — the
    Langfuse self-host has its own CORS + auth; we just hand the
    frontend the URL and let the browser hit it directly.
    """

    trace_id: str
    langfuse_url: str


class BacktestProxyRequest(BaseModel):
    """The frontend's POST body for kicking off a backtest run."""

    ticker: str = Field(..., min_length=1, max_length=10)
    start_date: str  # ISO date (YYYY-MM-DD)
    end_date: str
    horizon_hours: int = Field(default=4, ge=1, le=24)
