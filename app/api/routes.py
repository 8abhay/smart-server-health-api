"""HTTP routes for the health diagnostics API."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException

from app.core.config import Settings, get_settings
from app.schemas.health import HealthReportResponse
from app.services.llm_client import GroqChatClient, LLMClient
from app.services.metrics import MetricsCollectionError
from app.services.report import build_health_report

logger = logging.getLogger(__name__)

router = APIRouter()


def get_llm_client(settings: Settings = Depends(get_settings)) -> LLMClient:
    """Create the LLM client for the current request from configuration."""
    return GroqChatClient(
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        timeout=settings.llm_timeout_seconds,
    )


@router.get(
    "/api/health-report",
    response_model=HealthReportResponse,
    tags=["health"],
    summary="Live system health report with AI diagnostics",
)
def get_health_report(
    settings: Settings = Depends(get_settings),
    client: LLMClient = Depends(get_llm_client),
) -> HealthReportResponse:
    """Collect live metrics, classify health and return an AI-assisted report."""
    try:
        return build_health_report(settings, client)
    except MetricsCollectionError as exc:
        logger.error("Metrics collection failed: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="System metrics are temporarily unavailable.",
        ) from exc
