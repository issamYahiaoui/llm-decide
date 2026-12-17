"""Configuration from the environment (prefix `LLM_DECIDE_`)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Telemetry is on only when one of these standard OpenTelemetry variables is set (ADR 0006).
OTLP_ENDPOINT_VARS = ("OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LLM_DECIDE_", env_file=".env", extra="ignore")

    provider: Literal["fake", "openai", "anthropic"] = "fake"
    base_url: str | None = None
    api_key: SecretStr | None = None
    model: str = "fake-1"
    supports_logprobs: bool = True
    max_tokens_param: Literal["max_tokens", "max_completion_tokens"] = "max_completion_tokens"
    # Anthropic only: reasoning effort (left to the model's default when unset), and the output
    # token floor that leaves room for thinking before the one-word answer.
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    min_output_tokens: int = Field(default=1024, ge=1)
    fake_script: Path | None = None  # JSON: {"substring of input": Scripted, ...}
    # Decision cache directory; unset means no cache. Repeated identical requests are free.
    cache_dir: Path | None = None
    # JSON log lines on stderr (`--log-level` overrides); off by default, like telemetry.
    log_level: Literal["debug", "info", "warning", "error", "off"] = "off"
