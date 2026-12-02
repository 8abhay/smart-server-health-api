"""Deterministic health classification based on fixed thresholds.

Rules:
    utilization <= 70           -> HEALTHY
    70 < utilization <= 85      -> WARNING
    utilization > 85            -> CRITICAL

Overall severity priority: CRITICAL > WARNING > HEALTHY.
"""

from __future__ import annotations

import math
from typing import Iterable

from app.schemas.health import HealthStatus, SystemMetrics

WARNING_THRESHOLD_PERCENT = 70.0
CRITICAL_THRESHOLD_PERCENT = 85.0

_SEVERITY_RANK = {
    HealthStatus.HEALTHY: 0,
    HealthStatus.WARNING: 1,
    HealthStatus.CRITICAL: 2,
}


def classify_utilization(value: float) -> HealthStatus:
    """Classify a single utilization percentage.

    Raises:
        ValueError: If ``value`` is not a finite number.
    """
    if not math.isfinite(value):
        raise ValueError("Utilization must be a finite number.")
    if value > CRITICAL_THRESHOLD_PERCENT:
        return HealthStatus.CRITICAL
    if value > WARNING_THRESHOLD_PERCENT:
        return HealthStatus.WARNING
    return HealthStatus.HEALTHY


def overall_status(statuses: Iterable[HealthStatus]) -> HealthStatus:
    """Return the most severe status in ``statuses`` (HEALTHY if empty)."""
    worst = HealthStatus.HEALTHY
    for status in statuses:
        if _SEVERITY_RANK[status] > _SEVERITY_RANK[worst]:
            worst = status
    return worst


def evaluate_metrics(metrics: SystemMetrics) -> HealthStatus:
    """Compute the overall system status from all collected metrics."""
    return overall_status(
        classify_utilization(value)
        for value in (metrics.cpu_percent, metrics.memory_percent, metrics.disk_percent)
    )
