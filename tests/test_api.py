"""End-to-end tests for GET /api/health-report using FastAPI's TestClient.

Metrics and the LLM are controlled so results are deterministic and offline.
"""

import json
import re
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from app.api.routes import get_llm_client
from app.core.config import Settings, get_settings
from app.main import create_app
from app.schemas.health import SystemMetrics
from app.services import report as report_service
from app.services.ai_diagnostics import SYSTEM_PROMPT
from app.services.llm_client import GroqChatClient, LLMConnectionError, LLMTimeoutError
from app.services.metrics import MetricsCollectionError
from tests.test_ai_diagnostics import FakeLLM, VALID_REPLY

TIMESTAMP_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
EXPECTED_KEYS = {"timestamp", "status", "metrics", "ai_analysis"}
WARNING_METRICS = SystemMetrics(cpu_percent=76.5, memory_percent=68.2, disk_percent=54.0)


def _settings(api_key=None):
    return Settings(
        llm_api_key=api_key,
        llm_model="test-model",
        llm_timeout_seconds=1.0,
        disk_path="/",
    )


@pytest.fixture
def build_client(monkeypatch):
    """Return a factory producing a TestClient with controlled metrics and LLM."""

    def _build(metrics=WARNING_METRICS, llm=None, settings=None):
        monkeypatch.setattr(report_service, "collect_metrics", lambda disk_path, **_: metrics)
        app = create_app()
        app.dependency_overrides[get_settings] = lambda: settings or _settings()
        app.dependency_overrides[get_llm_client] = lambda: llm or FakeLLM(reply=VALID_REPLY)
        return TestClient(app)

    return _build


def test_success_returns_200_with_expected_schema(build_client):
    client = build_client()
    response = client.get("/api/health-report")

    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == EXPECTED_KEYS
    assert body["status"] == "WARNING"
    assert body["metrics"] == {"cpu_percent": 76.5, "memory_percent": 68.2, "disk_percent": 54.0}
    assert body["ai_analysis"] == json.loads(VALID_REPLY)


def test_timestamp_is_valid_utc_iso_8601(build_client):
    body = build_client().get("/api/health-report").json()

    assert TIMESTAMP_PATTERN.match(body["timestamp"])
    datetime.strptime(body["timestamp"], "%Y-%m-%dT%H:%M:%SZ")


def test_llm_cannot_override_deterministic_status(build_client):
    reply = '{"summary": "Everything is fine.", "recommendation": "None.", "status": "HEALTHY"}'
    body = build_client(llm=FakeLLM(reply=reply)).get("/api/health-report").json()

    assert body["status"] == "WARNING"
    assert body["ai_analysis"]["summary"] == "Everything is fine."


def test_llm_receives_actual_metrics_and_system_prompt(build_client):
    llm = FakeLLM(reply=VALID_REPLY)
    build_client(llm=llm).get("/api/health-report")

    system_prompt, user_prompt = llm.calls[0]
    assert system_prompt == SYSTEM_PROMPT
    assert "76.5" in user_prompt and "WARNING" in user_prompt


def test_missing_api_key_falls_back_with_same_structure(build_client):
    client = build_client(
        llm=GroqChatClient(api_key=None, model="m", timeout=1.0),
        settings=_settings(api_key=None),
    )
    response = client.get("/api/health-report")

    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == EXPECTED_KEYS
    assert body["status"] == "WARNING"
    assert body["metrics"]["cpu_percent"] == 76.5
    assert "76.5" in body["ai_analysis"]["summary"]


def test_timeout_falls_back_with_same_structure(build_client):
    body = build_client(llm=FakeLLM(error=LLMTimeoutError("slow"))).get("/api/health-report").json()
    assert set(body.keys()) == EXPECTED_KEYS
    assert body["ai_analysis"]["recommendation"]


def test_connection_error_falls_back(build_client):
    response = build_client(llm=FakeLLM(error=LLMConnectionError("down"))).get("/api/health-report")
    assert response.status_code == 200


def test_invalid_llm_json_falls_back(build_client):
    body = build_client(llm=FakeLLM(reply="not json at all")).get("/api/health-report").json()
    assert set(body.keys()) == EXPECTED_KEYS


def test_healthy_fallback_confirms_no_action(build_client):
    healthy = SystemMetrics(cpu_percent=10.0, memory_percent=20.0, disk_percent=30.0)
    body = build_client(
        metrics=healthy, llm=FakeLLM(error=LLMTimeoutError("slow"))
    ).get("/api/health-report").json()

    assert body["status"] == "HEALTHY"
    assert "No immediate action is needed" in body["ai_analysis"]["recommendation"]


def test_api_key_never_appears_in_response(build_client):
    secret = "gsk_SUPER_SECRET_VALUE_123"
    client = build_client(
        llm=FakeLLM(error=LLMConnectionError("could not connect")),
        settings=_settings(api_key=secret),
    )
    response = client.get("/api/health-report")

    assert secret not in response.text


def test_metrics_failure_returns_controlled_503(monkeypatch):
    def failing_collect(disk_path, **_):
        raise MetricsCollectionError("low-level detail that must not leak")

    monkeypatch.setattr(report_service, "collect_metrics", failing_collect)
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: _settings()
    app.dependency_overrides[get_llm_client] = lambda: FakeLLM(reply=VALID_REPLY)

    response = TestClient(app).get("/api/health-report")

    assert response.status_code == 503
    assert "low-level detail" not in response.text


def test_real_end_to_end_without_api_key_uses_real_metrics():
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: _settings(api_key=None)

    response = TestClient(app).get("/api/health-report")

    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == EXPECTED_KEYS
    assert body["status"] in {"HEALTHY", "WARNING", "CRITICAL"}
    for value in body["metrics"].values():
        assert isinstance(value, float)
        assert 0.0 <= value <= 100.0
    assert body["ai_analysis"]["summary"] and body["ai_analysis"]["recommendation"]

