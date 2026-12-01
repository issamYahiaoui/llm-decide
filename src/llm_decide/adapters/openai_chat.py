"""Adapter for any OpenAI-compatible Chat Completions endpoint (contract C4: base URL + key).

Works with OpenAI, vLLM, llama.cpp server, LiteLLM, OpenRouter and `llm-replay-proxy`.
Installed with the `openai` extra: `pip install "llm-decide[openai]"`.
"""

from __future__ import annotations

from typing import Literal

import openai
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from llm_decide.application.ports import Completion, CompletionRequest, ProviderError
from llm_decide.domain.outcome import FailureKind, Usage


def _failure_kind(exc: openai.OpenAIError) -> FailureKind:
    match exc:
        case openai.APITimeoutError():
            return FailureKind.TIMEOUT
        case openai.APIConnectionError():
            return FailureKind.CONNECTION_ERROR
        case openai.RateLimitError():
            return FailureKind.RATE_LIMITED
        case openai.BadRequestError() | openai.UnprocessableEntityError():
            return FailureKind.INVALID_REQUEST
        case _:
            return FailureKind.PROVIDER_ERROR


class OpenAIChatProvider:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        supports_logprobs: bool = True,
        max_tokens_param: Literal["max_tokens", "max_completion_tokens"] = "max_completion_tokens",
        client: AsyncOpenAI | None = None,
        max_retries: int = 2,
    ) -> None:
        self._client = client or AsyncOpenAI(
            base_url=base_url, api_key=api_key, max_retries=max_retries
        )
        self._supports_logprobs = supports_logprobs
        self._max_tokens_param = max_tokens_param

    @property
    def name(self) -> str:
        return "openai"

    @property
    def supports_logprobs(self) -> bool:
        return self._supports_logprobs

    async def complete(self, request: CompletionRequest) -> Completion:
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": m.content}
            if m.role == "system"
            else {"role": "user", "content": m.content}
            for m in request.messages
        ]
        want_logprobs = request.top_logprobs is not None and self._supports_logprobs
        limit = request.max_tokens
        try:
            response = await self._client.chat.completions.create(
                model=request.model,
                messages=messages,
                temperature=request.temperature,
                max_tokens=limit if self._max_tokens_param == "max_tokens" else openai.omit,
                max_completion_tokens=(
                    limit if self._max_tokens_param == "max_completion_tokens" else openai.omit
                ),
                logprobs=True if want_logprobs else openai.omit,
                top_logprobs=request.top_logprobs if want_logprobs else openai.omit,
                seed=request.seed if request.seed is not None else openai.omit,
            )
        except openai.OpenAIError as exc:
            raise ProviderError(_failure_kind(exc), str(exc)) from exc

        if not response.choices:
            raise ProviderError(FailureKind.PROVIDER_ERROR, "response had no choices")
        choice = response.choices[0]
        first: dict[str, float] | None = None
        content = choice.logprobs.content if choice.logprobs else None
        if content:
            first = {}
            for alt in content[0].top_logprobs:
                # Two raw tokens can normalise to the same key; keep each token's own value.
                first[alt.token] = max(alt.logprob, first.get(alt.token, float("-inf")))
        u = response.usage
        usage = Usage(
            requests=1,
            input_tokens=u.prompt_tokens if u else 0,
            output_tokens=u.completion_tokens if u else 0,
            cached_tokens=(
                (u.prompt_tokens_details.cached_tokens or 0) if u and u.prompt_tokens_details else 0
            ),
        )
        return Completion(
            text=choice.message.content or "", first_token_logprobs=first, usage=usage
        )
