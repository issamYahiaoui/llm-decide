"""Build providers from settings. Shared by the command line and the pytest plugin."""

from __future__ import annotations

from collections.abc import Mapping

from llm_decide.adapters.disk_cache import DiskCache
from llm_decide.adapters.fake import FakeProvider, Scripted
from llm_decide.adapters.files import load_script
from llm_decide.application.ports import ChatProvider, DecisionCache, LabelScorer
from llm_decide.config import Settings


def make_provider(settings: Settings, script: Mapping[str, Scripted] | None = None) -> ChatProvider:
    if settings.provider == "fake":
        # the explicit script (calibration fixtures) is matched before the file script
        merged = (
            {**(script or {}), **load_script(settings.fake_script)}
            if settings.fake_script
            else script
        )
        return FakeProvider(merged, supports_logprobs=settings.supports_logprobs)
    api_key = settings.api_key.get_secret_value() if settings.api_key else None
    if settings.provider == "anthropic":
        from llm_decide.adapters.anthropic_messages import (  # optional extra
            AnthropicMessagesProvider,
        )

        return AnthropicMessagesProvider(
            base_url=settings.base_url,
            api_key=api_key,
            effort=settings.effort,
            min_output_tokens=settings.min_output_tokens,
        )
    from llm_decide.adapters.openai_chat import OpenAIChatProvider  # optional extra

    return OpenAIChatProvider(
        base_url=settings.base_url,
        api_key=api_key,
        supports_logprobs=settings.supports_logprobs,
        max_tokens_param=settings.max_tokens_param,
    )


def make_cache(settings: Settings) -> DecisionCache | None:
    """A disk cache when `LLM_DECIDE_CACHE_DIR` (or `--cache`) names a directory."""
    return DiskCache(settings.cache_dir) if settings.cache_dir else None


def make_scorer(settings: Settings, provider: ChatProvider) -> LabelScorer | None:
    """The label scorer for `--method likelihood`: the fake scores itself; OpenAI-compatible
    endpoints score through `/v1/completions` on the same base URL. Anthropic has none."""
    if isinstance(provider, FakeProvider):
        return provider
    if settings.provider != "openai":
        return None
    from llm_decide.adapters.openai_completions import OpenAICompletionsScorer  # optional extra

    api_key = settings.api_key.get_secret_value() if settings.api_key else None
    return OpenAICompletionsScorer(base_url=settings.base_url, api_key=api_key)
