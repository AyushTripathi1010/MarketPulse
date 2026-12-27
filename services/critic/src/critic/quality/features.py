"""Pure feature-engineering for the forecast-quality meta-predictor.

Every function is PURE: deterministic, no I/O, no randomness, no network.
All features use past-only data (time t and earlier) — any use of t+1 or
later is a leakage bug per spec §4.

See docs/superpowers/specs/2026-12-28-critic-forecast-quality-meta-design.md §5
for the 16-feature list and per-feature rationale.
"""
from __future__ import annotations

from datetime import datetime

from marketplus_shared.models import Forecast, HistoricalAnalogue

from critic.quality.schemas import MarketContext

# Fixed feature order — MUST match what the XGBoost model was trained on.
# Changing this order invalidates saved models.
FEATURE_ORDER: list[str] = [
    # TFT-metadata (4)
    "interval_width_rel",
    "point_vs_last_price_rel",
    "attn_top_feature_weight",
    "attn_sentiment_share",
    # Market context (6)
    "vix_level",
    "vix_change_5d",
    "spy_realized_vol_20d",
    "ticker_realized_vol_20d",
    "vol_ratio",
    "trend_strength",
    # TFT calibration history (2)
    "trailing_cal_hit_rate_20",
    "trailing_cal_hit_rate_spy_20",
    # RAG analogue consensus (2)
    "rag_analogue_hit_rate",
    "rag_mean_similarity",
    # Calendar (2)
    "day_of_week",
    "is_month_end",
]


def _attn_top(attn: dict[str, float]) -> float:
    return max(attn.values(), default=0.0)


def _attn_sentiment_share(attn: dict[str, float]) -> float:
    return sum(v for k, v in attn.items() if "sentiment" in k.lower())


def build_feature_vector(
    forecast: Forecast,
    context: MarketContext,
    analogues: list[HistoricalAnalogue],
    *,
    analogue_hit_rate: float,
    t: datetime,
) -> dict[str, float]:
    """Compute the 16-feature vector for one (forecast, context, analogues) triple.

    Parameters
    ----------
    forecast : Forecast
        Current TFT output.
    context : MarketContext
        Market-wide state at time t (VIX, SPY vol, trailing calibration).
    analogues : list[HistoricalAnalogue]
        Top-3 RAG retrievals; may be empty (zero-fill features in that case).
    analogue_hit_rate : float
        Fraction of analogues whose own historical TFT forecasts hit — computed
        upstream by the caller (needs historical forecasts, not per-row here).
    t : datetime
        Time of the forecast. Used ONLY for calendar features.
    """
    denom_price = max(abs(forecast.predicted_price), 1e-9)
    interval_width_rel = (forecast.confidence_high - forecast.confidence_low) / denom_price

    # point_vs_last_price_rel requires the true last_close, which isn't on
    # Forecast. Pure feature-builder sets it to 0.0; the grader in
    # forecast_quality.py overrides it with the real value before prediction.
    point_vs_last_price_rel = 0.0

    attn = forecast.attention_weights or {}

    sim_scores = [a.similarity_score for a in analogues]
    rag_mean_similarity = sum(sim_scores) / len(sim_scores) if sim_scores else 0.0

    vol_ratio = context.ticker_realized_vol_20d / max(context.spy_realized_vol_20d, 1e-9)

    # calendar
    dow = int(t.weekday())  # 0=Mon .. 6=Sun; we cap at 4 (Fri) for markets
    dow = min(dow, 4)
    # month-end flag: is this within the last 3 business days of the month?
    is_month_end = int(t.day >= 26)

    return {
        "interval_width_rel": interval_width_rel,
        "point_vs_last_price_rel": point_vs_last_price_rel,
        "attn_top_feature_weight": _attn_top(attn),
        "attn_sentiment_share": _attn_sentiment_share(attn),
        "vix_level": context.vix_level,
        "vix_change_5d": context.vix_change_5d,
        "spy_realized_vol_20d": context.spy_realized_vol_20d,
        "ticker_realized_vol_20d": context.ticker_realized_vol_20d,
        "vol_ratio": vol_ratio,
        "trend_strength": context.trend_strength,
        "trailing_cal_hit_rate_20": context.trailing_cal_hit_rate_20,
        "trailing_cal_hit_rate_spy_20": context.trailing_cal_hit_rate_spy_20,
        "rag_analogue_hit_rate": float(analogue_hit_rate),
        "rag_mean_similarity": rag_mean_similarity,
        "day_of_week": float(dow),
        "is_month_end": float(is_month_end),
    }
