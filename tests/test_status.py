"""Tests for threshold classification and overall severity."""

import pytest

from app.schemas.health import HealthStatus, SystemMetrics
from app.services.status import classify_utilization, evaluate_metrics, overall_status


@pytest.mark.parametrize(
    "value, expected",
    [
        (0, HealthStatus.HEALTHY),
        (30, HealthStatus.HEALTHY),
        (70, HealthStatus.HEALTHY),
        (70.1, HealthStatus.WARNING),
        (71, HealthStatus.WARNING),
        (85, HealthStatus.WARNING),
        (85.1, HealthStatus.CRITICAL),
        (86, HealthStatus.CRITICAL),
        (100, HealthStatus.CRITICAL),
    ],
)
def test_threshold_boundaries(value, expected):
    assert classify_utilization(value) is expected


def test_non_finite_value_is_rejected():
    with pytest.raises(ValueError):
        classify_utilization(float("nan"))


def test_any_critical_metric_makes_overall_critical():
    metrics = SystemMetrics(cpu_percent=90, memory_percent=10, disk_percent=10)
    assert evaluate_metrics(metrics) is HealthStatus.CRITICAL


def test_critical_takes_priority_over_warning():
    metrics = SystemMetrics(cpu_percent=75, memory_percent=80, disk_percent=95)
    assert evaluate_metrics(metrics) is HealthStatus.CRITICAL


def test_multiple_warning_metrics_make_overall_warning():
    metrics = SystemMetrics(cpu_percent=75, memory_percent=80, disk_percent=10)
    assert evaluate_metrics(metrics) is HealthStatus.WARNING


def test_all_healthy_metrics_make_overall_healthy():
    metrics = SystemMetrics(cpu_percent=10, memory_percent=20, disk_percent=70)
    assert evaluate_metrics(metrics) is HealthStatus.HEALTHY


def test_overall_status_of_empty_iterable_is_healthy():
    assert overall_status([]) is HealthStatus.HEALTHY
