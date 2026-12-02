"""Response and domain schemas for the health report."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, field_validator


class HealthStatus(str, Enum):
    """Overall or per-metric health classification."""

    HEALTHY = "HEALTHY"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class SystemMetrics(BaseModel):
    """Live utilization percentages collected from the local machine."""

    cpu_percent: float = Field(ge=0, le=100)
    memory_percent: float = Field(ge=0, le=100)
    disk_percent: float = Field(ge=0, le=100)


class AIAnalysis(BaseModel):
    """Human-readable summary and recommendation (LLM-generated or fallback)."""

    summary: str = Field(min_length=1, max_length=600)
    recommendation: str = Field(min_length=1, max_length=400)

    @field_validator("summary", "recommendation")
    @classmethod
    def _strip_and_reject_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be blank")
        return stripped


class HealthReportResponse(BaseModel):
    """Body returned by GET /api/health-report."""

    timestamp: str
    status: HealthStatus
    metrics: SystemMetrics
    ai_analysis: AIAnalysis
