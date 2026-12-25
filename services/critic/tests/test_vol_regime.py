"""Tests for the v2 vol-regime Phi-3 classifier (additive to v1 direction classifier tests)."""
from marketplus_shared.models import RegimeLabel
from critic.classifier.phi3_regime import PROMPT_TEMPLATE_VOL, _parse_vol_label, stub_vol_regime


def test_vol_enum_values_exist():
    assert RegimeLabel.VOL_LOW.value == "vol_low"
    assert RegimeLabel.VOL_MED.value == "vol_med"
    assert RegimeLabel.VOL_HIGH.value == "vol_high"


def test_legacy_enum_values_still_exist():
    """v1 values must stay — the Phase 5 RAG seed corpus depends on them."""
    assert RegimeLabel.BULL.value == "bull"
    assert RegimeLabel.BEAR.value == "bear"
    assert RegimeLabel.SIDEWAYS.value == "sideways"


def test_parse_vol_label_happy_path():
    assert _parse_vol_label("vol_high") == RegimeLabel.VOL_HIGH
    assert _parse_vol_label("vol_low\n") == RegimeLabel.VOL_LOW
    assert _parse_vol_label("Answer: vol_med because ...") == RegimeLabel.VOL_MED


def test_parse_vol_label_unparseable_defaults_to_med():
    assert _parse_vol_label("I don't know") == RegimeLabel.VOL_MED
    assert _parse_vol_label("") == RegimeLabel.VOL_MED


def test_prompt_template_vol_ends_with_answer_cue():
    # The model was trained with "Answer: " as the final context before the label.
    assert PROMPT_TEMPLATE_VOL.rstrip().endswith("Answer:") or PROMPT_TEMPLATE_VOL.endswith("Answer: ")


def test_stub_vol_regime_returns_vol_med():
    r = stub_vol_regime("AAPL")
    assert r.label == RegimeLabel.VOL_MED
    assert r.confidence == 0.5
