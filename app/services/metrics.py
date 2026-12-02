"""Real-time system metrics collection using psutil."""

from __future__ import annotations

import psutil

from app.schemas.health import SystemMetrics


class MetricsCollectionError(RuntimeError):
    """Raised when local system metrics cannot be read."""


def collect_metrics(disk_path: str, cpu_interval: float = 0.5) -> SystemMetrics:
    """Collect CPU, memory and disk utilization percentages.

    Args:
        disk_path: Filesystem path whose disk utilization should be measured.
        cpu_interval: Seconds to sample CPU usage over (blocking).

    Returns:
        A validated ``SystemMetrics`` with values rounded to one decimal place.

    Raises:
        MetricsCollectionError: If any metric cannot be read.
    """
    try:
        cpu = psutil.cpu_percent(interval=cpu_interval)
        memory = psutil.virtual_memory().percent
        disk = psutil.disk_usage(disk_path).percent
    except (OSError, psutil.Error) as exc:
        raise MetricsCollectionError("Could not read system metrics.") from exc

    return SystemMetrics(
        cpu_percent=round(float(cpu), 1),
        memory_percent=round(float(memory), 1),
        disk_percent=round(float(disk), 1),
    )
