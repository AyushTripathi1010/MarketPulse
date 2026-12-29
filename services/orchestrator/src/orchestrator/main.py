"""
orchestrator — FastAPI entry point.

Phase 3: real /run endpoint that drives the full LangGraph pipeline.
The compiled graph is built once at lifespan startup and reused across
every request — graph compilation is cheap but not free, and a long-lived
service should pay it once.

Langfuse tracing is opt-in via env vars. Without it the graph still runs;
you just don't get a pretty UI showing the timeline.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from marketplus_shared.models import Critique, HealthResponse

from orchestrator.config import settings
from orchestrator.graph import build_graph
from orchestrator.schemas import CritiqueOnlyRequest, RunRequest, RunResponse
from orchestrator.tracing import init_langfuse, is_enabled, new_trace_id, trace_run

logger = logging.getLogger(__name__)

# Module-level compiled graph — built once in lifespan.
_graph: Any | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build the graph once + configure Langfuse if creds are available."""
    global _graph
    init_langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )
    _graph = build_graph()
    logger.info(
        "orchestrator ready. langfuse=%s graph_nodes=%s",
        is_enabled(),
        list(_graph.nodes.keys()),
    )
    yield


app = FastAPI(
    title="MarketPulse — Orchestrator",
    version="0.1.0",
    description="LangGraph state machine: data → forecast → critic → report → drift-check.",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        service="orchestrator",
        extras={
            "environment": settings.environment,
            "graph_ready": _graph is not None,
            "langfuse_enabled": is_enabled(),
        },
    )


@app.post("/critique-only", response_model=Critique)
def critique_only(req: CritiqueOnlyRequest) -> Critique:
    """Grade a Forecast via the critic service — no graph, no report.

    This is what the api_gateway's GET /forecast/{ticker} composite route
    calls after it has fetched a forecast from the forecast service. We
    could in principle have the gateway talk to the critic directly, but
    routing through the orchestrator keeps one place as the owner of the
    "how we talk to the critic" contract (headers, retries, timeout
    policy), which matters when that contract grows.

    Degrades gracefully: on critic failure returns an UNKNOWN Critique
    rather than raising, so the gateway can keep its contract intact.
    """
    body = {
        "forecast": req.forecast.model_dump(mode="json"),
        "recent_news": req.recent_news,
    }
    # last_close preference order: explicit request field → nested forecast field.
    # (The gateway can send either; the full-pipeline path only ever has the
    # nested one. Prefer the explicit field when both are present — lets a
    # caller override the forecast's recorded anchor with a fresher one.)
    last_close = (
        req.last_close if req.last_close is not None else req.forecast.last_close
    )
    if last_close is not None:
        body["last_close"] = last_close

    try:
        response = httpx.post(
            f"{settings.critic_url}/critique",
            json=body,
            timeout=30.0,
        )
        response.raise_for_status()
        return Critique.model_validate(response.json())
    except (httpx.HTTPError, ValueError) as e:
        logger.warning("critique_only: degraded due to %s", e)
        # Build the same degraded Critique shape critic_node produces so the
        # downstream frontend sees a consistent "UNKNOWN" badge regardless of
        # which call path produced it.
        from datetime import UTC, datetime

        from marketplus_shared.models import Regime, RegimeLabel
        return Critique(
            regime=Regime(
                label=RegimeLabel.SIDEWAYS,
                confidence=0.5,
                classified_at=datetime.now(UTC),
            ),
            analogues=[],
            confidence="UNKNOWN",
            reasoning=f"Critic agent unavailable; critique-only ran in degraded mode. Reason: {e}",
        )


@app.post("/run", response_model=RunResponse)
def run(req: RunRequest) -> RunResponse:
    """Execute the full pipeline for one ticker.

    Returns the trace id (which is also the run id) so the caller can
    look up the run in Langfuse or stream the markdown report later.
    """
    if _graph is None:
        raise HTTPException(status_code=503, detail="Graph not initialized.")

    trace_id = new_trace_id()
    initial_state = {
        "ticker": req.ticker,
        "horizon_hours": req.horizon_hours,
        "trace_id": trace_id,
    }

    with trace_run(trace_id, req.ticker, req.horizon_hours):
        # LangGraph's invoke runs every node synchronously. For long-running
        # branches we'd use ainvoke, but our nodes are sub-second HTTP calls.
        final_state = _graph.invoke(initial_state)

    return RunResponse(
        ticker=req.ticker,
        trace_id=trace_id,
        report_markdown=final_state.get("report_markdown", ""),
        drift_detected=bool(final_state.get("drift_detected", False)),
    )
