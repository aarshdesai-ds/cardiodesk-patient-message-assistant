"""Offline tests for the follow-up agent's blood pressure and red-flag tools. No model calls."""

import pytest

from cardiodesk.agents.tools import BP_BASIS, RED_FLAG_BASIS, check_red_flags, classify_bp


def bp(systolic, diastolic):
    return classify_bp.invoke({"systolic": systolic, "diastolic": diastolic})


def test_classify_bp_above_crisis_limit():
    assert bp(185, 95) == (
        "185/95: High Blood Pressure Stage 2. ABOVE a crisis limit (systolic above 180 or "
        f"diastolic above 120): flagged for urgent review.\n{BP_BASIS}"
    )


def test_classify_bp_below_crisis_limit():
    assert (
        bp(150, 85)
        == f"150/85: High Blood Pressure Stage 2. Not above the clinic's crisis limits.\n{BP_BASIS}"
    )


@pytest.mark.parametrize(("systolic", "diastolic"), [(50, 40), (90, 120)])
def test_classify_bp_rejects_implausible_readings(systolic, diastolic):
    assert (
        bp(systolic, diastolic) == f"{systolic}/{diastolic} is not a valid blood pressure reading."
    )


def test_check_red_flags_found():
    assert check_red_flags.invoke({"text": "I passed out and have chest pain"}) == (
        f"Emergency phrases found: chest pain, passed out.\n{RED_FLAG_BASIS}"
    )


def test_check_red_flags_none_found_does_not_rule_out_emergency():
    result = check_red_flags.invoke({"text": "all good"})
    assert result.startswith("No emergency phrases found.")
    assert "does not rule out an emergency" in result
