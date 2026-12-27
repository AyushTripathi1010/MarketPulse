"""Grader tests — threshold routing, stub fallback, feature-vector contract."""
from __future__ import annotations

from datetime import UTC, datetime

from critic.quality.forecast_quality import (
    STUB_GRADE,
    _grade_from_probability,
    grade_forecast,
)
from critic.quality.schemas import MarketContext
from marketplus_shared.models import Forecast


def _forecast() -> Forecast:
    return Forecast(
        ticker="AAPL", predicted_at=datetime(2026, 1, 1, tzinfo=UTC),
        horizon_hours=4, predicted_price=150.0,
        confidence_low=145.0, confidence_high=155.0,
        attention_weights={},
    )


def _context() -> MarketContext:
    return MarketContext(
        vix_level=18.0, vix_change_5d=0.0,
        spy_realized_vol_20d=0.012, ticker_realized_vol_20d=0.025,
        trend_strength=0.001,
        trailing_cal_hit_rate_20=0.80, trailing_cal_hit_rate_spy_20=0.80,
    )


def test_grade_from_probability_boundaries():
    # Default thresholds: HIGH >= 0.90, MED >= 0.65, else LOW
    assert _grade_from_probability(0.95, high_thresh=0.90, med_thresh=0.65) == "HIGH"
    assert _grade_from_probability(0.90, high_thresh=0.90, med_thresh=0.65) == "HIGH"
    assert _grade_from_probability(0.75, high_thresh=0.90, med_thresh=0.65) == "MED"
    assert _grade_from_probability(0.65, high_thresh=0.90, med_thresh=0.65) == "MED"
    assert _grade_from_probability(0.60, high_thresh=0.90, med_thresh=0.65) == "LOW"


def test_grade_forecast_returns_stub_when_model_missing(tmp_path, monkeypatch):
    """When the model file does not exist, grader returns the stub.

    Also resets the module-level `_model` / `_thresholds` cache so the test
    doesn't inherit a loaded model from a prior test (defensive — currently
    no test loads a real model, but prevents surprise coupling later).
    """
    missing = tmp_path / "nonexistent.pkl"
    monkeypatch.setattr(
        "critic.quality.forecast_quality.settings.forecast_quality_model_path",
        str(missing),
    )
    monkeypatch.setattr("critic.quality.forecast_quality._model", None)
    monkeypatch.setattr("critic.quality.forecast_quality._thresholds", None)
    result = grade_forecast(
        _forecast(), _context(), [], analogue_hit_rate=0.0,
        t=datetime(2026, 1, 1, tzinfo=UTC), last_close=149.0,
    )
    assert result == STUB_GRADE


def test_stub_grade_is_med():
    """Graceful-degradation grade is MED — neutral, matches existing stub pattern."""
    assert STUB_GRADE == "MED"
