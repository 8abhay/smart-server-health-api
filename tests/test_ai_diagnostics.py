"""Tests for LLM integration, response validation and fallback behaviour.

No real network calls are made: httpx.MockTransport simulates the provider.
"""

import json

import httpx
import pytest

from app.schemas.health import HealthStatus, SystemMetrics
from app.services.ai_diagnostics import (
    InvalidLLMResponseError,
    build_user_prompt,
    fallback_analysis,
    generate_analysis,
    parse_analysis,
)
from app.services.llm_client import (
    GroqChatClient,
    LLMConfigurationError,
    LLMConnectionError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
)

VALID_REPLY = json.dumps(
    {
        "summary": "CPU utilization is elevated at 76.5%.",
        "recommendation": "Check background processes consuming CPU.",
    }
)
WARNING_METRICS = SystemMetrics(cpu_percent=76.5, memory_percent=68.2, disk_percent=54.0)
HEALTHY_METRICS = SystemMetrics(cpu_percent=10.0, memory_percent=20.0, disk_percent=30.0)


class FakeLLM:
    """LLM stand-in returning a canned reply or raising a canned error."""

    def __init__(self, reply=None, error=None):
        self.reply = reply
        self.error = error
        self.calls = []

    def complete(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        if self.error is not None:
            raise self.error
        return self.reply


def _groq_with_handler(handler, api_key="test-key"):
    return GroqChatClient(
        api_key=api_key,
        model="test-model",
        timeout=1.0,
        transport=httpx.MockTransport(handler),
    )


def _chat_response(content):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


# --- Parsing and validation -------------------------------------------------


def test_parse_valid_structured_reply():
    analysis = parse_analysis(VALID_REPLY)
    assert analysis.summary == "CPU utilization is elevated at 76.5%."
    assert analysis.recommendation == "Check background processes consuming CPU."


def test_parse_accepts_markdown_fenced_json():
    analysis = parse_analysis(f"```json\n{VALID_REPLY}\n```")
    assert analysis.recommendation.startswith("Check background")


def test_parse_rejects_invalid_json():
    with pytest.raises(InvalidLLMResponseError):
        parse_analysis("this is not json")


def test_parse_rejects_empty_reply():
    with pytest.raises(InvalidLLMResponseError):
        parse_analysis("   ")


def test_parse_rejects_non_object_json():
    with pytest.raises(InvalidLLMResponseError):
        parse_analysis(json.dumps(["summary", "recommendation"]))


def test_parse_rejects_missing_recommendation():
    with pytest.raises(InvalidLLMResponseError):
        parse_analysis(json.dumps({"summary": "Only a summary."}))


def test_parse_rejects_blank_fields():
    with pytest.raises(InvalidLLMResponseError):
        parse_analysis(json.dumps({"summary": "   ", "recommendation": "Do something."}))


def test_parse_ignores_extra_keys_and_does_not_read_status():
    reply = json.dumps(
        {"summary": "ok", "recommendation": "none", "status": "CRITICAL", "cpu_percent": 99}
    )
    analysis = parse_analysis(reply)
    assert set(analysis.model_dump().keys()) == {"summary", "recommendation"}


# --- Prompt construction ----------------------------------------------------


def test_user_prompt_contains_actual_metrics_and_status():
    prompt = build_user_prompt(WARNING_METRICS, HealthStatus.WARNING)
    data = json.loads(prompt)
    assert data["overall_status"] == "WARNING"
    assert data["metrics"] == {"cpu_percent": 76.5, "memory_percent": 68.2, "disk_percent": 54.0}


# --- Groq client with mocked transport --------------------------------------


def test_groq_client_success_sends_auth_and_model():
    captured = {}

    def handler(request):
        captured["auth"] = request.headers["Authorization"]
        captured["body"] = json.loads(request.content)
        return _chat_response(VALID_REPLY)

    client = _groq_with_handler(handler)
    reply = client.complete("system", "user")

    assert reply == VALID_REPLY
    assert captured["auth"] == "Bearer test-key"
    assert captured["body"]["model"] == "test-model"
    assert captured["body"]["messages"][0]["role"] == "system"


def test_groq_client_missing_key_makes_no_request():
    called = {"count": 0}

    def handler(request):
        called["count"] += 1
        return _chat_response(VALID_REPLY)

    client = _groq_with_handler(handler, api_key=None)
    with pytest.raises(LLMConfigurationError):
        client.complete("system", "user")
    assert called["count"] == 0


def test_groq_client_timeout_maps_to_timeout_error():
    def handler(request):
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(LLMTimeoutError):
        _groq_with_handler(handler).complete("s", "u")


def test_groq_client_connection_error_maps_to_connection_error():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMConnectionError):
        _groq_with_handler(handler).complete("s", "u")


def test_groq_client_rate_limit_maps_to_rate_limit_error():
    def handler(request):
        return httpx.Response(429, json={"error": "too many requests"})

    with pytest.raises(LLMRateLimitError):
        _groq_with_handler(handler).complete("s", "u")


def test_groq_client_http_error_maps_to_provider_error():
    def handler(request):
        return httpx.Response(500, text="internal error")

    with pytest.raises(LLMProviderError):
        _groq_with_handler(handler).complete("s", "u")


def test_groq_client_unexpected_shape_maps_to_provider_error():
    def handler(request):
        return httpx.Response(200, json={"unexpected": True})

    with pytest.raises(LLMProviderError):
        _groq_with_handler(handler).complete("s", "u")


# --- Orchestration and fallback ---------------------------------------------


def test_generate_analysis_uses_llm_reply_when_valid():
    llm = FakeLLM(reply=VALID_REPLY)
    analysis = generate_analysis(WARNING_METRICS, HealthStatus.WARNING, llm)
    assert analysis.summary == "CPU utilization is elevated at 76.5%."
    assert len(llm.calls) == 1


@pytest.mark.parametrize(
    "error",
    [
        LLMConfigurationError("missing key"),
        LLMTimeoutError("timeout"),
        LLMConnectionError("connection"),
        LLMRateLimitError("rate"),
        LLMProviderError("provider"),
    ],
)
def test_generate_analysis_falls_back_on_llm_errors(error):
    analysis = generate_analysis(WARNING_METRICS, HealthStatus.WARNING, FakeLLM(error=error))
    assert "76.5" in analysis.summary
    assert analysis.recommendation


def test_generate_analysis_falls_back_on_invalid_json():
    analysis = generate_analysis(WARNING_METRICS, HealthStatus.WARNING, FakeLLM(reply="oops"))
    assert "CPU" in analysis.summary


def test_generate_analysis_falls_back_on_unexpected_exception():
    analysis = generate_analysis(
        WARNING_METRICS, HealthStatus.WARNING, FakeLLM(error=RuntimeError("bug"))
    )
    assert analysis.summary


def test_fallback_for_healthy_confirms_no_action_needed():
    analysis = fallback_analysis(HEALTHY_METRICS, HealthStatus.HEALTHY)
    assert "No immediate action is needed" in analysis.recommendation


def test_fallback_for_warning_targets_highest_metric():
    analysis = fallback_analysis(WARNING_METRICS, HealthStatus.WARNING)
    assert "CPU at 76.5%" in analysis.summary
    assert "background processes" in analysis.recommendation
