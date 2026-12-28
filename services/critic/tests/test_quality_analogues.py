"""Tests for honest `analogue_hit_rate` computation.

Replaces the 0.5 hardcoded placeholder. The hit rate is the fraction of
retrieved analogues whose outcome direction matched the TFT's predicted
direction. NaN when the computation is undefined.
"""
from __future__ import annotations

import math
from datetime import UTC, datetime

from marketplus_shared.models import HistoricalAnalogue, RegimeLabel

from critic.quality.analogues import compute_analogue_hit_rate


def _mk_analogue(outcome: float) -> HistoricalAnalogue:
    return HistoricalAnalogue(
        ticker="AAPL",
        occurred_at=datetime(2024, 1, 1, tzinfo=UTC),
        regime_then=RegimeLabel.SIDEWAYS,
        outcome_24h_return=outcome,
        news_summary="x",
        similarity_score=0.9,
    )


def test_empty_analogues_returns_nan():
    r = compute_analogue_hit_rate(predicted_price=100.0, last_close=99.0, analogues=[])
    assert math.isnan(r)


def test_nan_last_close_returns_nan():
    r = compute_analogue_hit_rate(
        predicted_price=100.0, last_close=math.nan, analogues=[_mk_analogue(0.01)]
    )
    assert math.isnan(r)


def test_flat_prediction_returns_nan():
    """No direction to compare analogue outcomes against → NaN."""
    r = compute_analogue_hit_rate(
        predicted_price=100.0, last_close=100.0, analogues=[_mk_analogue(0.01)]
    )
    assert math.isnan(r)


def test_all_analogues_agree_with_up_prediction():
    """TFT predicts up; all 3 analogues went up → hit_rate = 1.0."""
    r = compute_analogue_hit_rate(
        predicted_price=101.0,
        last_close=100.0,
        analogues=[_mk_analogue(0.01), _mk_analogue(0.015), _mk_analogue(0.02)],
    )
    assert r == 1.0


def test_split_analogues_half_agree():
    """TFT predicts up; 2 of 4 analogues went up → 0.5."""
    r = compute_analogue_hit_rate(
        predicted_price=101.0,
        last_close=100.0,
        analogues=[
            _mk_analogue(0.01),   # up (agree)
            _mk_analogue(0.02),   # up (agree)
            _mk_analogue(-0.01),  # down (disagree)
            _mk_analogue(-0.02),  # down (disagree)
        ],
    )
    assert r == 0.5


def test_down_prediction_with_down_analogues():
    """TFT predicts down; both analogues went down → 1.0."""
    r = compute_analogue_hit_rate(
        predicted_price=99.0,
        last_close=100.0,
        analogues=[_mk_analogue(-0.01), _mk_analogue(-0.02)],
    )
    assert r == 1.0


def test_flat_analogue_outcome_does_not_agree():
    """Analogue outcome exactly 0 is neither up nor down — disagrees with any directional prediction."""
    r = compute_analogue_hit_rate(
        predicted_price=101.0,
        last_close=100.0,
        analogues=[_mk_analogue(0.01), _mk_analogue(0.0)],
    )
    assert r == 0.5  # 1 agree out of 2
