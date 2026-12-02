"""AI diagnostic prompting, strict response validation and fallback logic.

The LLM is asked only for a summary and a recommendation. It receives the
metrics and the deterministic status, and its output is never allowed to change
either of them.
"""

from __future__ import annotations

import json
import logging
from typing import Dict

from pydantic import ValidationError

from app.schemas.health import AIAnalysis, HealthStatus, SystemMetrics
from app.services.llm_client import LLMClient, LLMError
from app.services.status import CRITICAL_THRESHOLD_PERCENT, WARNING_THRESHOLD_PERCENT

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a senior systems engineer reviewing a server's health.

You receive a JSON object with the current utilization metrics (percentages), the
overall status that was already determined by fixed thresholds, and those thresholds.

Respond ONLY with a JSON object containing exactly two string keys:
  "summary": a plain-English summary of 1 to 2 sentences describing the current state.
  "recommendation": one practical, actionable recommendation to optimize or fix the
     most likely bottleneck.

Rules:
- Use only the metrics provided. Never invent, estimate, or restate metrics that were not given.
- Do not question, change, or re-classify the provided status.
- If the overall status is HEALTHY, the recommendation must confirm that no immediate action is needed.
- Do not use markdown, code fences, or any text outside the JSON object.
"""

_METRIC_LABELS: Dict[str, str] = {
    "cpu_percent": "CPU",
    "memory_percent": "Memory",
    "disk_percent": "Disk",
}

_METRIC_RECOMMENDATIONS: Dict[str, str] = {
    "cpu_percent": (
        "Check background processes consuming high CPU cycles and stop or limit "
        "the ones you do not need."
    ),
    "memory_percent": (
        "Identify memory-heavy applications, close unused ones, and consider adding "
        "RAM if memory pressure persists."
    ),
    "disk_percent": (
        "Remove unneeded files, clear caches, or move large data to another drive "
        "to free up disk space."
    ),
}


class InvalidLLMResponseError(ValueError):
    """The LLM reply was not a valid analysis object."""


def build_user_prompt(metrics: SystemMetrics, status: HealthStatus) -> str:
    """Serialise metrics, status and thresholds into the user message."""
    payload = {
        "overall_status": status.value,
        "metrics": metrics.model_dump(),
        "thresholds": {
            "healthy_max_percent": WARNING_THRESHOLD_PERCENT,
            "warning_max_percent": CRITICAL_THRESHOLD_PERCENT,
        },
    }
    return json.dumps(payload, indent=2)


def _strip_code_fence(text: str) -> str:
    """Remove a Markdown code fence if the model added one despite instructions."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`").strip()
        if stripped.lower().startswith("json"):
            stripped = stripped[4:]
    return stripped.strip()


def parse_analysis(raw_text: str) -> AIAnalysis:
    """Parse and validate the LLM reply.

    Raises:
        InvalidLLMResponseError: If the reply is empty, not a JSON object, or is
            missing or has invalid ``summary`` or ``recommendation`` fields.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise InvalidLLMResponseError("LLM response was empty.")

    try:
        data = json.loads(_strip_code_fence(raw_text))
    except json.JSONDecodeError as exc:
        raise InvalidLLMResponseError("LLM response was not valid JSON.") from exc

    if not isinstance(data, dict):
        raise InvalidLLMResponseError("LLM response was not a JSON object.")

    try:
        return AIAnalysis.model_validate(
            {
                "summary": data.get("summary"),
                "recommendation": data.get("recommendation"),
            }
        )
    except ValidationError as exc:
        raise InvalidLLMResponseError(
            "LLM response is missing or has invalid required fields."
        ) from exc


def fallback_analysis(metrics: SystemMetrics, status: HealthStatus) -> AIAnalysis:
    """Build a deterministic summary and recommendation without the LLM."""
    values = metrics.model_dump()

    if status is HealthStatus.HEALTHY:
        return AIAnalysis(
            summary=(
                "All monitored metrics are within normal limits: "
                f"CPU {values['cpu_percent']}%, memory {values['memory_percent']}%, "
                f"disk {values['disk_percent']}%."
            ),
            recommendation="No immediate action is needed; continue routine monitoring.",
        )

    top_key = max(values, key=lambda key: values[key])
    return AIAnalysis(
        summary=(
            f"Overall status is {status.value}. The highest utilization is "
            f"{_METRIC_LABELS[top_key]} at {values[top_key]}%. AI-generated analysis "
            "is unavailable, so this summary is based on the collected metrics only."
        ),
        recommendation=_METRIC_RECOMMENDATIONS[top_key],
    )


def generate_analysis(
    metrics: SystemMetrics,
    status: HealthStatus,
    client: LLMClient,
) -> AIAnalysis:
    """Return an LLM-generated analysis, or a fallback if anything goes wrong.

    This function never raises. Failures are logged server-side only.
    """
    try:
        raw_reply = client.complete(SYSTEM_PROMPT, build_user_prompt(metrics, status))
        return parse_analysis(raw_reply)
    except LLMError as exc:
        logger.warning("LLM analysis unavailable (%s); using fallback.", exc)
    except InvalidLLMResponseError as exc:
        logger.warning("LLM response rejected (%s); using fallback.", exc)
    except Exception:  # noqa: BLE001 - the API must never crash on provider errors
        logger.exception("Unexpected error during AI analysis; using fallback.")
    return fallback_analysis(metrics, status)
