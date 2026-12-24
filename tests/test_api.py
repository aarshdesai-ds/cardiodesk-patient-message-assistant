"""Offline tests for the FastAPI service: no request here reaches the model."""

from fastapi.testclient import TestClient

from cardiodesk.api.routes import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_empty_message_is_rejected():
    assert client.post("/triage", json={"message": ""}).status_code == 422


def test_missing_case_returns_404():
    assert client.get("/cases/does-not-exist").status_code == 404


def test_routes():
    paths = {route.path for route in app.routes}
    assert {
        "/health",
        "/triage",
        "/followup",
        "/cases",
        "/cases/{case_id}",
        "/cases/{case_id}/review",
    } <= paths
