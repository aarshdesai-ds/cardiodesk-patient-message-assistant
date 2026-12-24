"""Offline tests for the rule-based safety layer. No model calls.

The expected values are what the code returns today. The crisis limits and the
choice of "or" over "and" are described in the README and have not been
reviewed by a clinician; these tests only keep them from changing by accident.
"""

from types import SimpleNamespace

import pytest

from cardiodesk.safety.safety import (
    check_safety,
    classify_blood_pressure,
    find_bp_readings,
    find_red_flags,
)


@pytest.mark.parametrize(
    ("reading", "category"),
    [
        ((181, 121), "Hypertensive Crisis"),
        ((185, 95), "High Blood Pressure Stage 2"),
        ((150, 85), "High Blood Pressure Stage 2"),
        ((135, 70), "High Blood Pressure Stage 1"),
        ((120, 80), "High Blood Pressure Stage 1"),
        ((125, 75), "Elevated"),
        ((118, 79), "Normal"),
    ],
)
def test_classify_blood_pressure(reading, category):
    assert classify_blood_pressure(*reading) == category


def test_find_bp_readings_finds_slash_readings_with_or_without_spaces():
    assert find_bp_readings("BP 190/125 and 140 / 90 today") == [(190, 125), (140, 90)]


@pytest.mark.parametrize("text", ["12/25", "1/2 cup", "300/200", "80/90", "999/99"])
def test_find_bp_readings_ignores_dates_fractions_and_implausible_values(text):
    assert find_bp_readings(text) == []


def test_find_red_flags_ignores_case_and_curly_apostrophes():
    assert find_red_flags("I CAN\u2019T BREATHE") == ["can't breathe"]


def test_find_red_flags_returns_every_match():
    assert find_red_flags("chest pain and I fainted") == ["chest pain", "fainted"]


@pytest.mark.parametrize("text", ["my chest hurts a bit", ""])
def test_find_red_flags_no_match(text):
    assert find_red_flags(text) == []


@pytest.mark.parametrize(
    ("message", "model_urgency", "is_emergency", "triggered_by"),
    [
        ("chest pain", "emergency", True, "both"),
        ("chest pain", "routine", True, "rules"),
        ("fine", "emergency", True, "model"),
        ("fine", "routine", False, "none"),
    ],
)
def test_check_safety_either_layer_triggers(message, model_urgency, is_emergency, triggered_by):
    result = check_safety(message, SimpleNamespace(urgency=model_urgency))
    assert result["is_emergency"] is is_emergency
    assert result["triggered_by"] == triggered_by
    assert result["model_urgency"] == model_urgency


def test_check_safety_uses_cautious_or_crisis_limit():
    # 185/95 is "Stage 2" in the table, but systolic above 180 alone raises the flag.
    result = check_safety("BP 185/95", SimpleNamespace(urgency="routine"))
    assert result["is_emergency"] is True
    assert result["triggered_by"] == "rules"
    assert result["bp_readings"] == ["185/95"]


def test_check_safety_reading_below_limits_is_not_flagged():
    result = check_safety("BP 175/115", SimpleNamespace(urgency="routine"))
    assert result["is_emergency"] is False
    assert result["bp_readings"] == []
