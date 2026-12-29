"""
Tests for the gateway proxy routes.

We mock httpx.AsyncClient at the module level so no real network calls
escape the test process. The mocking pattern is verbose but the contract
is small: ANY async POST/GET to a downstream URL is hijacked and gets
a canned response from a dict-of-routes.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from api_gateway import main as gw_main
from api_gateway.main import app
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# A tiny fake AsyncClient with route-keyed responses
# ---------------------------------------------------------------------------
class _FakeResponse:
    def __init__(self, status_code: int, body: dict) -> None:
        self.status_code = status_code
        self._body = body

    def json(self) -> dict:
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            import httpx
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}", request=None, response=None,  # type: ignore[arg-type]
            )


class _FakeAsyncClient:
    """Records calls + serves canned responses based on URL keyword match."""

    def __init__(self, routes: dict[str, _FakeResponse]) -> None:
        self._routes = routes
        self.calls: list[tuple[str, str, dict]] = []

    async def post(self, url: str, *, json: dict | None = None, **_kwargs: Any) -> _FakeResponse:
        self.calls.append(("POST", url, json or {}))
        for key, resp in self._routes.items():
            if key in url:
                return resp
        return _FakeResponse(404, {"detail": f"no fake route for {url}"})

    async def get(self, url: str, **_kwargs: Any) -> _FakeResponse:
        self.calls.append(("GET", url, {}))
        for key, resp in self._routes.items():
            if key in url:
                return resp
        return _FakeResponse(404, {"detail": f"no fake route for {url}"})

    async def aclose(self) -> None:
        pass


def _forecast_payload() -> dict:
    return {
        "ticker": "AAPL",
        "predicted_at": datetime.now(UTC).isoformat(),
        "horizon_hours": 4,
        "predicted_price": 187.32,
        "confidence_low": 185.10,
        "confidence_high": 189.50,
        "attention_weights": {},
    }


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------
def test_health_includes_proxy_urls() -> None:
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["service"] == "api_gateway"
        assert "forecast_url" in body["extras"]


# ---------------------------------------------------------------------------
# /forecast/{ticker}
# ---------------------------------------------------------------------------
def test_forecast_happy_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forecast proxy returns wrapped LatestForecastResponse."""
    fake = _FakeAsyncClient({
        "/predict": _FakeResponse(200, _forecast_payload()),
        "/critique-only": _FakeResponse(404, {}),  # critique unavailable
    })

    with TestClient(app) as client:
        monkeypatch.setattr(gw_main, "_client", fake)
        r = client.get("/forecast/AAPL")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["ticker"] == "AAPL"
        assert body["forecast"]["predicted_price"] == 187.32
        # Critique was 404 → None on the wrapper, not an error.
        assert body["critique"] is None


def test_forecast_with_critique(monkeypatch: pytest.MonkeyPatch) -> None:
    """When critique is available, it is included in the response."""
    critique_payload = {
        "regime": {"label": "bull", "confidence": 0.85, "classified_at": datetime.now(UTC).isoformat()},
        "analogues": [],
        "confidence": "HIGH",
        "reasoning": "Strong upward momentum.",
    }
    fake = _FakeAsyncClient({
        "/predict": _FakeResponse(200, _forecast_payload()),
        "/critique-only": _FakeResponse(200, critique_payload),
    })
    with TestClient(app) as client:
        monkeypatch.setattr(gw_main, "_client", fake)
        r = client.get("/forecast/AAPL")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["critique"] is not None
        assert body["critique"]["confidence"] == "HIGH"
        assert body["critique"]["regime"]["label"] == "bull"


def test_forecast_returns_503_when_service_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forecast service 5xx → 503 from gateway (not generic 500)."""
    fake = _FakeAsyncClient({"/predict": _FakeResponse(500, {"detail": "boom"})})
    with TestClient(app) as client:
        monkeypatch.setattr(gw_main, "_client", fake)
        r = client.get("/forecast/AAPL")
        assert r.status_code == 503


# ---------------------------------------------------------------------------
# /reports
# ---------------------------------------------------------------------------
def test_reports_returns_empty_when_no_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without an S3 bucket configured, /reports returns [] (no error)."""
    monkeypatch.setattr(gw_main.settings, "s3_bucket", "")
    with TestClient(app) as client:
        r = client.get("/reports")
        assert r.status_code == 200
        assert r.json() == []


# ---------------------------------------------------------------------------
# /reports/body
# ---------------------------------------------------------------------------
def test_report_body_rejects_bad_key_prefix() -> None:
    """Hard 400 for keys that don't look like our 'reports/...md' layout."""
    with TestClient(app) as client:
        r = client.get("/reports/body", params={"s3_key": "../etc/passwd"})
        assert r.status_code == 400
        r2 = client.get("/reports/body", params={"s3_key": "reports/foo.txt"})
        assert r2.status_code == 400


def test_report_body_returns_stub_when_no_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    """No bucket configured → return a readable 'bucket unavailable' body (no 500)."""
    monkeypatch.setattr(gw_main.settings, "s3_bucket", "")
    with TestClient(app) as client:
        r = client.get(
            "/reports/body",
            params={"s3_key": "reports/dt=2026-05-24/ticker=AAPL/abc-def.md"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["ticker"] == "AAPL"
        assert "S3_BUCKET is not configured" in body["markdown"]


def test_report_body_fetches_from_s3(monkeypatch: pytest.MonkeyPatch) -> None:
    """When bucket + key are present, the markdown body is returned verbatim."""
    monkeypatch.setattr(gw_main.settings, "s3_bucket", "test-bucket")

    class _FakeS3:
        def get_object(self, *, Bucket: str, Key: str) -> dict:  # noqa: N803
            # boto3 lowercase convention would be `bucket`/`key` for params, but
            # the actual boto3 API uses PascalCase kwargs — mirror that.
            assert Bucket == "test-bucket"
            assert Key.startswith("reports/")
            return {
                "Body": _FakeStreamingBody(b"# Hello AAPL\n\nThis is the body."),
                "LastModified": datetime(2026, 5, 24, tzinfo=UTC),
            }

    class _FakeStreamingBody:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def read(self) -> bytes:
            return self._data

    # Patch boto3.client used inside the endpoint
    import api_gateway.main as module_under_test

    monkeypatch.setattr(
        "boto3.client",
        lambda *_args, **_kwargs: _FakeS3(),
        raising=False,
    )
    # Guarantee the lazy import inside the endpoint picks up our patched boto3
    import boto3  # noqa: F401 — needed so sys.modules has an entry for patching
    _ = module_under_test  # silence unused-import for future readers

    with TestClient(app) as client:
        r = client.get(
            "/reports/body",
            params={"s3_key": "reports/dt=2026-05-24/ticker=AAPL/abc.md"},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["ticker"] == "AAPL"
        assert body["markdown"].startswith("# Hello AAPL")


# ---------------------------------------------------------------------------
# /backtest
# ---------------------------------------------------------------------------
def test_backtest_proxies_to_backtest_service(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_body = {"ticker": "AAPL", "metrics": {"sharpe": 1.2}, "num_bars": 100}
    fake = _FakeAsyncClient({"/run": _FakeResponse(200, fake_body)})
    with TestClient(app) as client:
        monkeypatch.setattr(gw_main, "_client", fake)
        r = client.post(
            "/backtest",
            json={
                "ticker": "AAPL",
                "start_date": "2026-01-01",
                "end_date": "2026-01-31",
            },
        )
        assert r.status_code == 200, r.text
        assert r.json() == fake_body
        # Verify the gateway threaded the request through.
        post_calls = [c for c in fake.calls if c[0] == "POST"]
        assert any("/run" in url for _, url, _ in post_calls)


def test_backtest_503_on_downstream_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeAsyncClient({"/run": _FakeResponse(502, {"detail": "boom"})})
    with TestClient(app) as client:
        monkeypatch.setattr(gw_main, "_client", fake)
        r = client.post(
            "/backtest",
            json={"ticker": "AAPL", "start_date": "2026-01-01", "end_date": "2026-01-31"},
        )
        assert r.status_code == 503


# ---------------------------------------------------------------------------
# /traces/{id}
# ---------------------------------------------------------------------------
def test_traces_returns_langfuse_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gw_main.settings, "langfuse_host", "https://langfuse.example.com")
    with TestClient(app) as client:
        r = client.get("/traces/abc-123")
        assert r.status_code == 200
        body = r.json()
        assert body["trace_id"] == "abc-123"
        assert body["langfuse_url"] == "https://langfuse.example.com/trace/abc-123"


def test_traces_strips_trailing_slash_from_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defensive: host with a trailing slash shouldn't produce a double-slash URL."""
    monkeypatch.setattr(gw_main.settings, "langfuse_host", "https://langfuse.example.com/")
    with TestClient(app) as client:
        r = client.get("/traces/abc-123")
        assert r.json()["langfuse_url"] == "https://langfuse.example.com/trace/abc-123"
