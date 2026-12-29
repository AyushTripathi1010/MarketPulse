"""Tests for POST /critique-only — the gateway's composite path.

The endpoint forwards to the critic service's /critique with a few niceties:
  - `last_close` is threaded through only when present (critic's grader uses
    it to compute point_vs_last_price_rel; absent → NaN sentinel there).
  - Critic failure returns a degraded Critique (UNKNOWN) rather than raising,
    so the gateway can always render a response.
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from marketplus_shared.models import Forecast
from orchestrator.main import app


def _forecast_payload(*, last_close: float | None = 187.0) -> dict[str, Any]:
    fc = Forecast(
        ticker="AAPL",
        predicted_at=datetime.now(UTC),
        horizon_hours=4,
        predicted_price=187.5,
        confidence_low=185.0,
        confidence_high=190.0,
        last_close=last_close,
    )
    return fc.model_dump(mode="json")


def test_critique_only_forwards_to_critic(
    monkeypatch: pytest.MonkeyPatch, sample_critique_payload: dict[str, Any]
) -> None:
    """Happy path: critic returns a Critique, we hand it back verbatim."""
    posted: dict[str, Any] = {}

    class _FakeResp:
        status_code = 200

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return sample_critique_payload

    def _fake_post(url: str, *, json: dict, **_kwargs: Any) -> _FakeResp:
        posted["url"] = url
        posted["json"] = json
        return _FakeResp()

    import orchestrator.main as main_mod
    monkeypatch.setattr(main_mod.httpx, "post", _fake_post)

    client = TestClient(app)
    r = client.post(
        "/critique-only",
        json={"forecast": _forecast_payload(), "recent_news": ["earnings beat"]},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["confidence"] == "MEDIUM"
    # Verify the gateway's payload reached the critic unchanged.
    assert posted["url"].endswith("/critique")
    assert posted["json"]["recent_news"] == ["earnings beat"]
    # last_close was present on the forecast → should be forwarded.
    assert posted["json"]["last_close"] == 187.0


def test_critique_only_omits_last_close_when_absent(
    monkeypatch: pytest.MonkeyPatch, sample_critique_payload: dict[str, Any]
) -> None:
    """Request without last_close → body must NOT include the key.

    Why it matters: a None value in the JSON would be type-validated by the
    critic as 'present with value null' rather than 'omitted'. Omitting
    lets the critic's default kick in explicitly.
    """
    posted: dict[str, Any] = {}

    class _FakeResp:
        status_code = 200

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return sample_critique_payload

    def _fake_post(url: str, *, json: dict, **_kwargs: Any) -> _FakeResp:
        posted["json"] = json
        return _FakeResp()

    import orchestrator.main as main_mod
    monkeypatch.setattr(main_mod.httpx, "post", _fake_post)

    client = TestClient(app)
    r = client.post(
        "/critique-only",
        json={"forecast": _forecast_payload(last_close=None), "recent_news": []},
    )
    assert r.status_code == 200, r.text
    assert "last_close" not in posted["json"]


def test_critique_only_degrades_on_critic_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Critic 5xx → endpoint returns UNKNOWN Critique, not an HTTP error.

    Preserves the gateway's ability to render a forecast page even when
    the critic is down. The reasoning field surfaces the underlying cause
    so the user knows what happened.
    """
    import httpx

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise httpx.ConnectError("critic unreachable")

    import orchestrator.main as main_mod
    monkeypatch.setattr(main_mod.httpx, "post", _boom)

    client = TestClient(app)
    r = client.post(
        "/critique-only",
        json={"forecast": _forecast_payload(), "recent_news": []},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["confidence"] == "UNKNOWN"
    assert "degraded" in body["reasoning"].lower()
