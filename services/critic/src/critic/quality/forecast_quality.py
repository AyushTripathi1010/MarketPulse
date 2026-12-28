"""Load the trained XGBoost meta-predictor + calibrated thresholds, grade forecasts.

Graceful degradation: when the model artifact is absent, returns STUB_GRADE
('MED') — same pattern as the Phase 3 Groq stub and the Phase 4 Phi-3 stub.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np

from marketplus_shared.models import Forecast, HistoricalAnalogue

from critic.config import settings
from critic.quality.features import FEATURE_ORDER, build_feature_vector
from critic.quality.schemas import MarketContext

log = logging.getLogger(__name__)

ConfidenceGrade = Literal["HIGH", "MED", "LOW"]
STUB_GRADE: ConfidenceGrade = "MED"

_model = None
_thresholds: dict[str, float] | None = None


def _load_model_once():
    """Lazy-load the XGBoost model on first call; cache globally."""
    global _model, _thresholds
    if _model is not None and _thresholds is not None:
        return _model, _thresholds

    model_path = Path(settings.forecast_quality_model_path)
    thresh_path = Path(settings.forecast_quality_thresholds_path)
    if not model_path.exists() or not thresh_path.exists():
        return None, None

    import pickle  # deferred so graceful-degrade path doesn't need pickle
    with model_path.open("rb") as f:
        _model = pickle.load(f)
    with thresh_path.open() as f:
        _thresholds = json.load(f)
    log.info("forecast_quality: loaded model=%s thresholds=%s", model_path, _thresholds)
    return _model, _thresholds


def _grade_from_probability(p: float, *, high_thresh: float, med_thresh: float) -> ConfidenceGrade:
    if p >= high_thresh:
        return "HIGH"
    if p >= med_thresh:
        return "MED"
    return "LOW"


def grade_forecast(
    forecast: Forecast,
    context: MarketContext,
    analogues: list[HistoricalAnalogue],
    *,
    analogue_hit_rate: float,
    t: datetime,
    last_close: float,
) -> ConfidenceGrade:
    """Grade a TFT forecast's trustworthiness.

    Returns HIGH/MED/LOW by thresholding the XGBoost probability that the
    forecast's realized outcome will land in its [p10, p90] interval.

    Degrades to STUB_GRADE ('MED') if the model artifact is not present.
    """
    model, thresholds = _load_model_once()
    if model is None or thresholds is None:
        log.info("forecast_quality: model artifact missing — returning stub %r", STUB_GRADE)
        return STUB_GRADE

    fv = build_feature_vector(
        forecast, context, analogues,
        analogue_hit_rate=analogue_hit_rate, t=t,
    )
    # Override point_vs_last with the real value. If last_close is NaN
    # (caller doesn't know the true last close — see CritiqueRequest.last_close
    # docs), propagate NaN so XGBoost's native missing-value handling applies
    # rather than silently zeroing a trained-on feature.
    import math
    if math.isnan(last_close):
        fv["point_vs_last_price_rel"] = float("nan")
    else:
        denom = max(abs(last_close), 1e-9)
        fv["point_vs_last_price_rel"] = (forecast.predicted_price - last_close) / denom

    row = np.array([[fv[k] for k in FEATURE_ORDER]], dtype=np.float32)
    proba = float(model.predict_proba(row)[0, 1])

    return _grade_from_probability(
        proba,
        high_thresh=float(thresholds.get("high", 0.90)),
        med_thresh=float(thresholds.get("med", 0.65)),
    )
