"""Integration test: /critique uses the forecast-quality grader to populate confidence.

When the grader's model artifact is missing (CI case, no model file shipped),
it returns 'MED' which maps to 'MEDIUM'. The response confidence must reflect
that, NOT the Groq judge's own HIGH/MEDIUM/LOW output.
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from marketplus_shared.models import (
    Critique,
    Forecast,
    Regime,
    RegimeLabel,
)

from critic import main as main_module
from critic.main import app


@pytest.fixture
def client() -> TestClient:
    """TestClient that triggers the FastAPI lifespan (RAG index builds here)."""
    with TestClient(app) as c:
        yield c


def _forecast_json() -> dict[str, Any]:
    return Forecast(
        ticker="AAPL",
        predicted_at=datetime.now(UTC),
        horizon_hours=4,
        predicted_price=187.32,
        confidence_low=185.10,
        confidence_high=189.50,
    ).model_dump(mode="json")


def _stub_critique() -> Critique:
    """A Critique stub with HIGH confidence — simulates Groq judge output."""
    return Critique(
        regime=Regime(
            label=RegimeLabel.BULL,
            confidence=0.85,
            classified_at=datetime.now(UTC),
        ),
        analogues=[],
        confidence="HIGH",
        reasoning="mocked by groq judge",
    )


def test_critique_meta_grader_maps_med_to_medium(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When no model artifact is present, grader stubs 'MED' → response confidence='MEDIUM'.

    The Groq judge returns 'HIGH', but the meta-predictor (stub-safe) overrides
    confidence with 'MEDIUM'. This verifies the wiring end-to-end in CI where
    no XGBoost model file is shipped.
    """
    monkeypatch.setattr(main_module.settings, "groq_api_key", "fake-groq")
    monkeypatch.setattr(main_module.settings, "hf_token", "")  # BM25-only RAG

    # Groq judge returns HIGH — the grader should override this.
    monkeypatch.setattr(main_module, "judge", lambda *_a, **_kw: _stub_critique())

    # Force grader into stub mode: point model path at a nonexistent file and
    # reset the module-level cache so _load_model_once() re-evaluates.
    monkeypatch.setattr(
        "critic.quality.forecast_quality.settings.forecast_quality_model_path",
        "/nonexistent/model.pkl",
    )
    monkeypatch.setattr("critic.quality.forecast_quality._model", None)
    monkeypatch.setattr("critic.quality.forecast_quality._thresholds", None)

    r = client.post(
        "/critique",
        json={
            "forecast": _forecast_json(),
            "recent_news": ["AAPL earnings beat"],
            "snapshot": None,
        },
    )
    assert r.status_code == 200
    body = r.json()
    # Grader stubs to 'MED', which maps to 'MEDIUM' — not Groq's 'HIGH'.
    assert body["confidence"] == "MEDIUM"
