"""Configuration from the environment (prefix `LLM_DECIDE_`)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LLM_DECIDE_", env_file=".env", extra="ignore")

    provider: Literal["fake", "openai"] = "fake"
    base_url: str | None = None
    api_key: SecretStr | None = None
    model: str = "fake-1"
    supports_logprobs: bool = True
    max_tokens_param: Literal["max_tokens", "max_completion_tokens"] = "max_completion_tokens"
    fake_script: Path | None = None  # JSON: {"substring of input": Scripted, ...}
