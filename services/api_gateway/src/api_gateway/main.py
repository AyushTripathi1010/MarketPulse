"""
api_gateway — FastAPI entry point.

Phase 8: the Next.js dashboard talks ONLY to this service. We proxy to
forecast, critic (via orchestrator), backtest, and surface trace URLs to
the Langfuse self-host.

Why a gateway at all?
  - CORS is centralized here, not in every backend service.
  - Frontend has ONE URL to remember; backend layout can refactor freely.
  - Auth + rate-limit (Phase 9) hooks land here once, protect everything.
  - The frontend's contract is OUR contract — internal service models can
    evolve without breaking the dashboard.

Why call services via httpx rather than import their code in-process?
  - Same independent-deploy principle the orchestrator uses. The gateway
    runs as its own Lambda; downstream services run as their own Lambdas.
    Each scales separately, each can fail separately.
  - This Lambda's container image stays small (~50 MB) because it doesn't
    need torch / langgraph / qdrant-client / etc.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from marketplus_shared.models import Critique, Forecast, HealthResponse

from api_gateway.config import settings
from api_gateway.schemas import (
    BacktestProxyRequest,
    LatestForecastResponse,
    ReportBody,
    ReportSummary,
    TraceUrlResponse,
)

logger = logging.getLogger(__name__)

# Module-level httpx client pool. Built once on startup, reused per request.
# Reusing the pool means HTTP/2 keep-alive across downstream calls, which
# matters at scale (saves ~30ms TLS handshake per call).
_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create the httpx pool on startup; close on shutdown."""
    global _client
    _client = httpx.AsyncClient(timeout=httpx.Timeout(20.0))
    logger.info(
        "api_gateway starting. forecast=%s backtest=%s",
        settings.forecast_url,
        settings.backtest_url,
    )
    try:
        yield
    finally:
        await _client.aclose()
        _client = None


app = FastAPI(
    title="MarketPulse — API Gateway",
    version="0.1.0",
    description="Public API gateway; proxies authenticated requests to internal services.",
    lifespan=lifespan,
)

# CORS so the Next.js frontend can call us from the browser.
# Localhost:3000 (npm run dev) + production Vercel URLs added at deploy time
# via the FRONTEND_ORIGIN env var → cors_allow_origins config field.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allow_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        service="api_gateway",
        extras={
            "environment": settings.environment,
            "forecast_url": settings.forecast_url,
            "backtest_url": settings.backtest_url,
        },
    )


# ---------------------------------------------------------------------------
# /forecast/{ticker} — proxy to forecast service /predict
# ---------------------------------------------------------------------------
@app.get("/forecast/{ticker}", response_model=LatestForecastResponse)
async def get_latest_forecast(ticker: str, horizon_hours: int = 4) -> LatestForecastResponse:
    """Fetch the latest forecast (+ critique) for one ticker.

    Behavior under failure:
      - Forecast service down → return 503 (the frontend should show
        a 'forecaster offline' banner, not a generic 5xx).
      - Critique fails → forecast still returned with critique=None
        (graceful degradation; frontend renders a 'no critique' badge).
    """
    if _client is None:
        raise HTTPException(status_code=503, detail="HTTP client not ready (still starting up)")

    # 1. Forecast — required. Failure here is a hard 503.
    try:
        r = await _client.post(
            f"{settings.forecast_url}/predict",
            json={"ticker": ticker, "horizon_hours": horizon_hours},
        )
        r.raise_for_status()
        forecast = Forecast.model_validate(r.json())
    except (httpx.HTTPError, ValueError) as e:
        logger.warning("forecast proxy failed for %s: %s", ticker, e)
        raise HTTPException(
            status_code=503,
            detail=f"forecast service unavailable: {e}",
        ) from e

    # 2. Critique — optional. We fetch it for richer UI but degrade gracefully.
    critique: Critique | None = None
    try:
        critique_payload: dict = {
            "forecast": forecast.model_dump(mode="json"),
            "recent_news": [],
        }
        # Thread `last_close` through so the critic's forecast-quality grader
        # can compute `point_vs_last_price_rel` with a real value — when the
        # forecast service returned the field, pass it along; the orchestrator
        # and critic schemas both accept Optional[float].
        if forecast.last_close is not None:
            critique_payload["last_close"] = forecast.last_close
        cr = await _client.post(
            f"{settings.orchestrator_url}/critique-only",
            json=critique_payload,
        )
        if cr.status_code == 200:
            critique = Critique.model_validate(cr.json())
    except (httpx.HTTPError, ValueError) as e:
        logger.info("critique unavailable for %s (continuing without): %s", ticker, e)

    return LatestForecastResponse(
        ticker=ticker,
        fetched_at=datetime.now(UTC),
        forecast=forecast,
        critique=critique,
    )


# ---------------------------------------------------------------------------
# /reports — list intelligence briefs in S3
# ---------------------------------------------------------------------------
@app.get("/reports", response_model=list[ReportSummary])
async def list_reports(limit: int = 20) -> list[ReportSummary]:
    """Return recent intelligence briefs.

    Reads from S3 in production (cron writes one per ticker per hour).
    For local dev without S3 we return an empty list — the frontend
    shows a "no reports yet — wait for the cron to fire" placeholder.
    """
    if not settings.s3_bucket:
        return []

    # Import boto3 lazily so the unit tests don't need it.
    import boto3

    s3 = boto3.client("s3", region_name=settings.aws_region)
    # We list under reports/ prefix; the Hive layout means newest are
    # lexically last when sorted by date partition.
    try:
        resp = s3.list_objects_v2(
            Bucket=settings.s3_bucket,
            Prefix="reports/",
            MaxKeys=limit * 5,  # over-fetch since we'll filter by suffix
        )
    except Exception as e:  # noqa: BLE001 — S3 listing failure shouldn't 500
        logger.warning("reports listing failed: %s", e)
        return []

    contents = resp.get("Contents", [])
    # Sort by LastModified descending so the newest are first.
    contents.sort(key=lambda o: o.get("LastModified", datetime.min), reverse=True)

    out: list[ReportSummary] = []
    for obj in contents[:limit]:
        key = obj["Key"]
        # Key shape: reports/dt=YYYY-MM-DD/ticker=AAPL/<trace_id>.md
        # Parse cheaply with split rather than a regex.
        parts = key.split("/")
        ticker = ""
        trace_id = ""
        for p in parts:
            if p.startswith("ticker="):
                ticker = p.removeprefix("ticker=")
            if p.endswith(".md"):
                trace_id = p.removesuffix(".md")
        if not ticker:
            continue
        out.append(
            ReportSummary(
                ticker=ticker,
                generated_at=obj.get("LastModified", datetime.now(UTC)),
                s3_key=key,
                trace_id=trace_id,
                confidence="",  # the listing doesn't have it; the body does
            )
        )
    return out


# ---------------------------------------------------------------------------
# /reports/body — fetch the markdown body of one intelligence brief
# ---------------------------------------------------------------------------
@app.get("/reports/body", response_model=ReportBody)
async def get_report_body(s3_key: str) -> ReportBody:
    """Return the markdown body of one report.

    The key comes from the /reports listing. We don't trust the client to
    hit any key — we require it to start with 'reports/' (matches the
    prefix the cron Lambda writes under). This prevents a trivial object-
    enumeration via the gateway.

    Why query-param rather than path-param: S3 keys contain slashes
    (`reports/dt=YYYY-MM-DD/ticker=AAPL/<trace>.md`) and FastAPI's path
    parameter would interpret those as sub-routes. `s3_key=...` keeps the
    whole value opaque at the router level.
    """
    if not s3_key.startswith("reports/") or not s3_key.endswith(".md"):
        raise HTTPException(
            status_code=400,
            detail="s3_key must start with 'reports/' and end with '.md'",
        )
    if not settings.s3_bucket:
        # Degraded local-dev path — the Phase 8 UX is "no bucket → empty list",
        # the same must hold here. Return a stub ReportBody so the frontend
        # renders a readable "no bucket configured" state rather than a 500.
        return ReportBody(
            s3_key=s3_key,
            ticker=_parse_ticker_from_key(s3_key),
            markdown=(
                "# Report body unavailable\n\n"
                "S3_BUCKET is not configured on the gateway, so the markdown "
                "body cannot be fetched. Populate `S3_BUCKET` in your `.env` "
                "and restart the gateway."
            ),
        )

    import boto3  # lazy — unit tests don't need boto3 on the import path

    s3 = boto3.client("s3", region_name=settings.aws_region)
    try:
        obj = s3.get_object(Bucket=settings.s3_bucket, Key=s3_key)
    except Exception as e:  # noqa: BLE001 — surface a clean 404 instead of 500
        logger.warning("report body fetch failed for %s: %s", s3_key, e)
        raise HTTPException(status_code=404, detail=f"report not found: {s3_key}") from e

    body_bytes = obj["Body"].read()
    try:
        markdown = body_bytes.decode("utf-8")
    except UnicodeDecodeError as e:
        raise HTTPException(status_code=500, detail="report body is not utf-8") from e

    return ReportBody(
        s3_key=s3_key,
        ticker=_parse_ticker_from_key(s3_key),
        generated_at=obj.get("LastModified"),
        markdown=markdown,
    )


def _parse_ticker_from_key(s3_key: str) -> str:
    """Pull `ticker=AAPL` out of a Hive-partitioned S3 key; "" on miss."""
    for segment in s3_key.split("/"):
        if segment.startswith("ticker="):
            return segment.removeprefix("ticker=")
    return ""


# ---------------------------------------------------------------------------
# /backtest — proxy to backtest service /run
# ---------------------------------------------------------------------------
@app.post("/backtest")
async def run_backtest(req: BacktestProxyRequest) -> dict:
    """Kick off a backtest. Pure passthrough — returns whatever /backtest/run does.

    We DON'T model the response on the gateway side: the backtest service
    owns its result schema; we let it flow through.
    """
    if _client is None:
        raise HTTPException(status_code=503, detail="HTTP client not ready")

    try:
        r = await _client.post(
            f"{settings.backtest_url}/run",
            json={
                "ticker": req.ticker,
                "start_date": req.start_date,
                "end_date": req.end_date,
                "horizon_hours": req.horizon_hours,
            },
            timeout=120.0,  # backtests can take a while
        )
        r.raise_for_status()
    except httpx.HTTPError as e:
        raise HTTPException(
            status_code=503,
            detail=f"backtest service unavailable: {e}",
        ) from e

    return r.json()


# ---------------------------------------------------------------------------
# /traces/{trace_id} — return the Langfuse URL the frontend embeds
# ---------------------------------------------------------------------------
@app.get("/traces/{trace_id}", response_model=TraceUrlResponse)
def get_trace_url(trace_id: str) -> TraceUrlResponse:
    """Return the Langfuse public URL for embedding in an iframe.

    We don't proxy the Langfuse UI through ourselves — the self-host has
    its own CORS + auth; we just hand the URL to the browser.
    """
    return TraceUrlResponse(
        trace_id=trace_id,
        langfuse_url=f"{settings.langfuse_host.rstrip('/')}/trace/{trace_id}",
    )
