"""Tests for psutil-based metric collection (psutil calls are mocked)."""

from types import SimpleNamespace

import psutil
import pytest

from app.core import config as config_module
from app.services import metrics as metrics_service
from app.services.metrics import MetricsCollectionError, collect_metrics


def test_collect_metrics_returns_rounded_numeric_values(monkeypatch):
    monkeypatch.setattr(metrics_service.psutil, "cpu_percent", lambda interval: 42.345)
    monkeypatch.setattr(
        metrics_service.psutil, "virtual_memory", lambda: SimpleNamespace(percent=55.56)
    )
    monkeypatch.setattr(
        metrics_service.psutil, "disk_usage", lambda path: SimpleNamespace(percent=10.04)
    )

    result = collect_metrics("/")

    assert result.cpu_percent == 42.3
    assert result.memory_percent == 55.6
    assert result.disk_percent == 10.0
    assert all(isinstance(v, float) for v in result.model_dump().values())


def test_disk_path_is_passed_through(monkeypatch):
    seen = {}

    def fake_disk_usage(path):
        seen["path"] = path
        return SimpleNamespace(percent=1.0)

    monkeypatch.setattr(metrics_service.psutil, "cpu_percent", lambda interval: 1.0)
    monkeypatch.setattr(
        metrics_service.psutil, "virtual_memory", lambda: SimpleNamespace(percent=1.0)
    )
    monkeypatch.setattr(metrics_service.psutil, "disk_usage", fake_disk_usage)

    collect_metrics("/custom/path")

    assert seen["path"] == "/custom/path"


def test_missing_disk_path_raises_controlled_error(monkeypatch):
    monkeypatch.setattr(metrics_service.psutil, "cpu_percent", lambda interval: 1.0)
    monkeypatch.setattr(
        metrics_service.psutil, "virtual_memory", lambda: SimpleNamespace(percent=1.0)
    )

    def failing_disk_usage(path):
        raise FileNotFoundError(path)

    monkeypatch.setattr(metrics_service.psutil, "disk_usage", failing_disk_usage)

    with pytest.raises(MetricsCollectionError):
        collect_metrics("/does/not/exist")


def test_psutil_error_raises_controlled_error(monkeypatch):
    def failing_cpu(interval):
        raise psutil.Error("boom")

    monkeypatch.setattr(metrics_service.psutil, "cpu_percent", failing_cpu)

    with pytest.raises(MetricsCollectionError):
        collect_metrics("/")


def test_real_metrics_are_numeric_and_within_range():
    result = collect_metrics(config_module.default_disk_path(), cpu_interval=0.1)

    for value in result.model_dump().values():
        assert isinstance(value, float)
        assert 0.0 <= value <= 100.0


def test_default_disk_path_is_platform_specific(monkeypatch):
    monkeypatch.setattr(config_module.platform, "system", lambda: "Windows")
    assert config_module.default_disk_path() == "C:\\"

    monkeypatch.setattr(config_module.platform, "system", lambda: "Linux")
    assert config_module.default_disk_path() == "/"
