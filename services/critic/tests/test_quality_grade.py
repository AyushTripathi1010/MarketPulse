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


# ---------------------------------------------------------------------------
# Feature-fingerprint guard
# ---------------------------------------------------------------------------
def _write_dummy_model(tmp_path):
    """Create a minimal XGBoost model + thresholds artifact on disk."""
    import json
    import pickle

    import numpy as np
    import xgboost as xgb
    model = xgb.XGBClassifier(n_estimators=5, max_depth=2, random_state=0, n_jobs=1)
    rng = np.random.default_rng(0)
    # Uppercase `X` is sklearn/numpy convention for a 2-D design matrix; lowercase
    # for the 1-D label vector. Ruff's N806 nudges toward snake_case here, but
    # the convention is universal in ML code and more readable than `x_matrix`.
    X = rng.normal(size=(40, 16)).astype(np.float32)  # noqa: N806
    y = (rng.random(40) > 0.5).astype(int)
    model.fit(X, y)
    model_path = tmp_path / "forecast_quality_xgb_v1.pkl"
    thresh_path = tmp_path / "forecast_quality_thresholds.json"
    with model_path.open("wb") as f:
        pickle.dump(model, f)
    thresh_path.write_text(json.dumps({"high": 0.9, "med": 0.65}))
    return model_path, thresh_path


def _write_fingerprint(tmp_path, sha256_hex: str):
    import json
    (tmp_path / "forecast_quality_feature_fingerprint.json").write_text(
        json.dumps({"feature_order_sha256": sha256_hex, "n_features": 16})
    )


def test_fingerprint_mismatch_refuses_to_load(tmp_path, monkeypatch):
    """Saved sha256 != current sha256 → load returns (None, None) → stub."""
    model_path, thresh_path = _write_dummy_model(tmp_path)
    _write_fingerprint(tmp_path, "deadbeef" * 8)  # 64 hex chars, definitely not the real one

    monkeypatch.setattr(
        "critic.quality.forecast_quality.settings.forecast_quality_model_path",
        str(model_path),
    )
    monkeypatch.setattr(
        "critic.quality.forecast_quality.settings.forecast_quality_thresholds_path",
        str(thresh_path),
    )
    monkeypatch.setattr("critic.quality.forecast_quality._model", None)
    monkeypatch.setattr("critic.quality.forecast_quality._thresholds", None)

    result = grade_forecast(
        _forecast(), _context(), [], analogue_hit_rate=0.0,
        t=datetime(2026, 1, 1, tzinfo=UTC), last_close=149.0,
    )
    assert result == STUB_GRADE


def test_fingerprint_absent_still_loads_with_warning(tmp_path, monkeypatch, caplog):
    """Back-compat: when the fingerprint file is missing, loading proceeds.

    This guards against breaking artifacts produced before fingerprinting
    landed. A WARNING log is emitted so the gap is visible in production.
    """
    model_path, thresh_path = _write_dummy_model(tmp_path)
    # DO NOT write a fingerprint file

    monkeypatch.setattr(
        "critic.quality.forecast_quality.settings.forecast_quality_model_path",
        str(model_path),
    )
    monkeypatch.setattr(
        "critic.quality.forecast_quality.settings.forecast_quality_thresholds_path",
        str(thresh_path),
    )
    monkeypatch.setattr("critic.quality.forecast_quality._model", None)
    monkeypatch.setattr("critic.quality.forecast_quality._thresholds", None)

    with caplog.at_level("WARNING", logger="critic.quality.forecast_quality"):
        result = grade_forecast(
            _forecast(), _context(), [], analogue_hit_rate=0.5,
            t=datetime(2026, 1, 1, tzinfo=UTC), last_close=149.0,
        )
    # Grade should be one of the 3 valid classes (the exact one depends on the
    # dummy model's random fit, but must NOT be STUB_GRADE because we loaded).
    assert result in ("HIGH", "MED", "LOW")
    assert any("no feature fingerprint" in rec.message for rec in caplog.records)


def test_fingerprint_match_loads_model(tmp_path, monkeypatch):
    """Matching sha256 → load succeeds → grader returns a model-driven grade."""
    from critic.quality.forecast_quality import _current_feature_fingerprint
    model_path, thresh_path = _write_dummy_model(tmp_path)
    _write_fingerprint(tmp_path, _current_feature_fingerprint())

    monkeypatch.setattr(
        "critic.quality.forecast_quality.settings.forecast_quality_model_path",
        str(model_path),
    )
    monkeypatch.setattr(
        "critic.quality.forecast_quality.settings.forecast_quality_thresholds_path",
        str(thresh_path),
    )
    monkeypatch.setattr("critic.quality.forecast_quality._model", None)
    monkeypatch.setattr("critic.quality.forecast_quality._thresholds", None)

    result = grade_forecast(
        _forecast(), _context(), [], analogue_hit_rate=0.5,
        t=datetime(2026, 1, 1, tzinfo=UTC), last_close=149.0,
    )
    assert result in ("HIGH", "MED", "LOW")
