"""Centralised application configuration.

All environment-driven settings are read here, so the rest of the code never
touches ``os.environ`` directly.
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass, field
from typing import Mapping, Optional

DEFAULT_LLM_MODEL = "llama-3.1-8b-instant"
DEFAULT_LLM_TIMEOUT_SECONDS = 10.0


def default_disk_path() -> str:
    """Return the platform-appropriate root path used for disk utilization."""
    return "C:\\" if platform.system() == "Windows" else "/"


def _parse_timeout(raw_value: Optional[str]) -> float:
    """Parse the LLM timeout, falling back to the default on invalid input."""
    if not raw_value:
        return DEFAULT_LLM_TIMEOUT_SECONDS
    try:
        timeout = float(raw_value)
    except ValueError:
        return DEFAULT_LLM_TIMEOUT_SECONDS
    return timeout if timeout > 0 else DEFAULT_LLM_TIMEOUT_SECONDS


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    # repr=False keeps the secret out of logs and debugging output.
    llm_api_key: Optional[str] = field(repr=False)
    llm_model: str
    llm_timeout_seconds: float
    disk_path: str

    @classmethod
    def from_env(cls, environ: Optional[Mapping[str, str]] = None) -> "Settings":
        """Build settings from an environment mapping (defaults to ``os.environ``)."""
        env = os.environ if environ is None else environ
        api_key = (env.get("LLM_API_KEY") or "").strip() or None
        model = (env.get("LLM_MODEL") or "").strip() or DEFAULT_LLM_MODEL
        disk_path = (env.get("DISK_PATH") or "").strip() or default_disk_path()
        return cls(
            llm_api_key=api_key,
            llm_model=model,
            llm_timeout_seconds=_parse_timeout(env.get("LLM_TIMEOUT_SECONDS")),
            disk_path=disk_path,
        )


def get_settings() -> Settings:
    """FastAPI dependency that returns the current settings."""
    return Settings.from_env()
