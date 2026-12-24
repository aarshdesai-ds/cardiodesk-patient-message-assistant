"""Offline tests for routing, the nurse-review payload and saved cases. No model calls."""

from types import SimpleNamespace

import pytest

from cardiodesk.graph.cardio_graph import route_by_intent, route_by_safety
from cardiodesk.graph.graph_nodes import make_review_payload
from cardiodesk.graph.storage import config_for, serde
from cardiodesk.prompts.schemas import MessageAnalysis


def test_route_by_safety():
    assert route_by_safety({"safety": {"is_emergency": True}}) == "emergency"
    assert route_by_safety({"safety": {"is_emergency": False}}) == "normal"


@pytest.mark.parametrize(
    ("intent", "route"),
    [
        ("medication_question", "medication"),
        ("symptom_report", "symptom"),
        ("education_question", "info"),
        ("admin_request", "info"),
    ],
)
def test_route_by_intent(intent, route):
    assert route_by_intent({"analysis": SimpleNamespace(intent=intent)}) == route


def test_review_payload_lists_each_source_once():
    state = {
        "message": "m",
        "summary": "s",
        "analysis": SimpleNamespace(intent="symptom_report", urgency="urgent"),
        "reply": "r",
        "sources": [{"source_title": "A"}, {"source_title": "B"}, {"source_title": "A"}],
    }
    assert make_review_payload(state) == {
        "message": "m",
        "summary": "s",
        "intent": "symptom_report",
        "urgency": "urgent",
        "draft": "r",
        "sources": ["A", "B"],
    }


def test_saved_analysis_loads_back_as_message_analysis():
    # If the allow-list in storage.py names the wrong module, LangGraph returns a
    # plain dict here instead of raising an error, and saved cases cannot resume.
    analysis = MessageAnalysis(
        topic="blood pressure",
        intent="symptom_report",
        red_flags=[],
        urgency="routine",
        patient_name="Ann",
    )
    loaded = serde.loads_typed(serde.dumps_typed(analysis))
    assert isinstance(loaded, MessageAnalysis)
    assert loaded == analysis


def test_config_for():
    assert config_for("abc") == {"configurable": {"thread_id": "case-abc"}}
