"""Feature-engineering tests for the forecast-quality meta-predictor.

Tests here are DETERMINISTIC — no randomness, no network, no model loads.
"""
from __future__ import annotations

from datetime import UTC, datetime

import pytest

from critic.quality.features import FEATURE_ORDER, build_feature_vector
from critic.quality.schemas import MarketContext
from marketplus_shared.models import Forecast, HistoricalAnalogue, RegimeLabel


def _sample_forecast() -> Forecast:
    return Forecast(
        ticker="AAPL",
        predicted_at=datetime(2026, 1, 1, tzinfo=UTC),
        horizon_hours=4,
        predicted_price=150.0,
        confidence_low=145.0,
        confidence_high=155.0,
        attention_weights={"close_lag_1": 0.4, "sentiment_24h": 0.1, "rsi_14": 0.5},
    )


def _sample_context() -> MarketContext:
    return MarketContext(
        vix_level=18.0, vix_change_5d=-1.5,
        spy_realized_vol_20d=0.012, ticker_realized_vol_20d=0.025,
        trend_strength=0.0008,
        trailing_cal_hit_rate_20=0.80, trailing_cal_hit_rate_spy_20=0.82,
    )


def _sample_analogues() -> list[HistoricalAnalogue]:
    return [
        HistoricalAnalogue(
            ticker="AAPL", occurred_at=datetime(2024, 5, 1, tzinfo=UTC),
            regime_then=RegimeLabel.BULL, outcome_24h_return=0.012,
            news_summary="earnings beat", similarity_score=0.91,
        ),
        HistoricalAnalogue(
            ticker="AAPL", occurred_at=datetime(2024, 3, 2, tzinfo=UTC),
            regime_then=RegimeLabel.SIDEWAYS, outcome_24h_return=0.002,
            news_summary="quiet day", similarity_score=0.85,
        ),
        HistoricalAnalogue(
            ticker="AAPL", occurred_at=datetime(2023, 11, 3, tzinfo=UTC),
            regime_then=RegimeLabel.BULL, outcome_24h_return=0.015,
            news_summary="product launch", similarity_score=0.80,
        ),
    ]


def test_feature_order_has_16_names():
    assert len(FEATURE_ORDER) == 16
    assert len(set(FEATURE_ORDER)) == 16  # all unique


def test_build_feature_vector_returns_all_keys():
    fv = build_feature_vector(
        _sample_forecast(), _sample_context(), _sample_analogues(),
        analogue_hit_rate=0.67, t=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert set(fv.keys()) == set(FEATURE_ORDER)


def test_build_feature_vector_is_deterministic():
    f, c, a, t = _sample_forecast(), _sample_context(), _sample_analogues(), datetime(2026, 1, 1, tzinfo=UTC)
    v1 = build_feature_vector(f, c, a, analogue_hit_rate=0.67, t=t)
    v2 = build_feature_vector(f, c, a, analogue_hit_rate=0.67, t=t)
    assert v1 == v2


def test_interval_width_rel_matches_formula():
    fv = build_feature_vector(
        _sample_forecast(), _sample_context(), _sample_analogues(),
        analogue_hit_rate=0.67, t=datetime(2026, 1, 1, tzinfo=UTC),
    )
    # (155 - 145) / 150 == 0.0666...
    assert abs(fv["interval_width_rel"] - (10.0 / 150.0)) < 1e-9


def test_attn_sentiment_share_sums_sentiment_keys_only():
    fv = build_feature_vector(
        _sample_forecast(), _sample_context(), _sample_analogues(),
        analogue_hit_rate=0.67, t=datetime(2026, 1, 1, tzinfo=UTC),
    )
    # Only sentiment_24h = 0.1 in the sample forecast
    assert abs(fv["attn_sentiment_share"] - 0.1) < 1e-9


def test_day_of_week_is_integer_0_to_4():
    for day in range(5):  # Mon-Fri; markets don't trade weekends but tests just check encoding
        fv = build_feature_vector(
            _sample_forecast(), _sample_context(), _sample_analogues(),
            analogue_hit_rate=0.67,
            t=datetime(2026, 1, 5 + day, tzinfo=UTC),  # 2026-01-05 is a Monday
        )
        assert 0 <= fv["day_of_week"] <= 4


# ---------------------------------------------------------------------------
# is_month_end — must fire only on the last 3 business days of the month
# ---------------------------------------------------------------------------
def _fv_on(t: datetime) -> dict[str, float]:
    return build_feature_vector(
        _sample_forecast(), _sample_context(), _sample_analogues(),
        analogue_hit_rate=0.67, t=t,
    )


def test_is_month_end_fires_on_final_3_business_days_of_january_2026():
    # Jan 2026: last 3 business days are Wed Jan 28, Thu Jan 29, Fri Jan 30.
    # (Jan 31 is a Saturday.)
    for day in (28, 29, 30):
        fv = _fv_on(datetime(2026, 1, day, tzinfo=UTC))
        assert fv["is_month_end"] == 1.0, f"expected EOM on 2026-01-{day}"


def test_is_month_end_is_false_before_last_3_bdays_of_january_2026():
    # Jan 27 (Tue) is the 4th-last business day — should NOT fire.
    fv = _fv_on(datetime(2026, 1, 27, tzinfo=UTC))
    assert fv["is_month_end"] == 0.0


def test_is_month_end_false_mid_month():
    # Mid-month → not EOM
    for day in (1, 7, 14, 20):
        fv = _fv_on(datetime(2026, 1, day, tzinfo=UTC))
        assert fv["is_month_end"] == 0.0


def test_is_month_end_handles_february_short_month():
    # Feb 2026 last 3 business days: Wed Feb 25, Thu Feb 26, Fri Feb 27.
    for day in (25, 26, 27):
        fv = _fv_on(datetime(2026, 2, day, tzinfo=UTC))
        assert fv["is_month_end"] == 1.0
    # Feb 24 (Tue) is the 4th-last — should NOT fire.
    assert _fv_on(datetime(2026, 2, 24, tzinfo=UTC))["is_month_end"] == 0.0


def test_is_month_end_fires_on_last_day_even_if_weekend():
    # Jan 31 2026 is a Saturday — anchors to the next weekday (Mon Feb 2),
    # which is in a different month, so the flag must fire.
    fv = _fv_on(datetime(2026, 1, 31, tzinfo=UTC))
    assert fv["is_month_end"] == 1.0


def test_is_month_end_older_coarse_proxy_would_misfire():
    """Regression: the old `t.day >= 26` proxy fired on Jan 26 (Mon) — 5th-last business day.

    The fixed implementation must NOT fire there.
    """
    fv = _fv_on(datetime(2026, 1, 26, tzinfo=UTC))
    assert fv["is_month_end"] == 0.0


def test_build_feature_vector_handles_nan_analogue_hit_rate():
    """Grader passes NaN when hit rate is undefined — must not crash."""
    fv = build_feature_vector(
        _sample_forecast(), _sample_context(), _sample_analogues(),
        analogue_hit_rate=float("nan"), t=datetime(2026, 1, 1, tzinfo=UTC),
    )
    import math
    assert math.isnan(fv["rag_analogue_hit_rate"])
    # All other keys must still be present and numeric.
    for key in [k for k in fv if k != "rag_analogue_hit_rate"]:
        assert isinstance(fv[key], (int, float))
