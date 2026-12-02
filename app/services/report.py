"""Orchestrates metrics collection, classification and AI analysis."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from app.core.config import Settings
from app.schemas.health import HealthReportResponse
from app.services.ai_diagnostics import generate_analysis
from app.services.llm_client import LLMClient
from app.services.metrics import collect_metrics
from app.services.status import evaluate_metrics

_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def utc_timestamp(now: Optional[datetime] = None) -> str:
    """Return an ISO 8601 UTC timestamp such as ``2026-12-02T12:30:00Z``."""
    current = now or datetime.now(timezone.utc)
    return current.astimezone(timezone.utc).strftime(_TIMESTAMP_FORMAT)


def build_health_report(settings: Settings, client: LLMClient) -> HealthReportResponse:
    """Collect live metrics, classify them and attach the AI analysis.

    Raises:
        MetricsCollectionError: Only if local metrics cannot be read at all.
            LLM failures never propagate; they produce a fallback analysis.
    """
    metrics = collect_metrics(settings.disk_path)
    status = evaluate_metrics(metrics)
    analysis = generate_analysis(metrics, status, client)
    return HealthReportResponse(
        timestamp=utc_timestamp(),
        status=status,
        metrics=metrics,
        ai_analysis=analysis,
    )
