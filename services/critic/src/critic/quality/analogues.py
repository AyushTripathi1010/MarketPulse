"""Compute `rag_analogue_hit_rate` from retrieved historical analogues.

The forecast-quality grader takes a `rag_analogue_hit_rate` feature — the
fraction of historically similar setups whose own outcome agreed with the
current TFT forecast's direction. Naive hardcoding (previous: 0.5) would
give the model a constant per-request value, meaning the feature carries
zero signal at serving time.

The honest computation used here:

    direction_predicted = sign(predicted_price - last_close)  # +1 up, -1 down, 0 flat
    for each analogue a:
        agree = (sign(a.outcome_24h_return) == direction_predicted)
    hit_rate = mean(agree over analogues)

When:
    - analogues is empty → return NaN (XGBoost missing-value handling).
    - last_close is unknown → return NaN (we cannot compute direction).
    - predicted move is flat (sign == 0) → return NaN (undefined direction match).

Returning NaN rather than 0.5 is deliberate: 0.5 is a legitimate hit rate for
a coin-flip signal; NaN tells the model "I have no observation" and lets
XGBoost's default-direction split route the row to the trained-missing branch.
"""
from __future__ import annotations

import math

from marketplus_shared.models import HistoricalAnalogue


def _sign(x: float) -> int:
    """Return +1 if x > 0, -1 if x < 0, 0 otherwise. Treats NaN as 0."""
    if math.isnan(x):
        return 0
    if x > 0:
        return 1
    if x < 0:
        return -1
    return 0


def compute_analogue_hit_rate(
    predicted_price: float,
    last_close: float,
    analogues: list[HistoricalAnalogue],
) -> float:
    """Fraction of analogues whose outcome direction agreed with the TFT prediction.

    Returns NaN when the computation is undefined (no analogues, missing
    last_close, or flat prediction) so the grader can propagate NaN to XGBoost.
    """
    if not analogues:
        return float("nan")
    if math.isnan(last_close):
        return float("nan")
    direction = _sign(predicted_price - last_close)
    if direction == 0:
        return float("nan")
    agrees = sum(1 for a in analogues if _sign(a.outcome_24h_return) == direction)
    return agrees / len(analogues)
