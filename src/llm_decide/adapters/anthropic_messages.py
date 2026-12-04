"""Adapter for the Anthropic Messages API, through the official `anthropic` SDK (2.x).

The Messages API returns no log-probabilities, so this provider always takes the sampling path.
Installed with the `anthropic` extra: `pip install "llm-decide[anthropic]"`.

Two request settings of the sampling path do not reach the API:
- `temperature`: the current API version samples every request at the model's default
  temperature and rejects the field, so each sample is an independent draw at that default;
- `seed`: the API has no seed, so sampled runs are not reproducible against a real model.

Current models think before they answer, and thinking counts against `max_tokens`. A one-token
answer limit would leave no room for the answer, so the adapter raises the limit to
`min_output_tokens` and reads only the text blocks of the response.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import anthropic
from anthropic import AsyncAnthropic
from anthropic.types import MessageParam, OutputConfigParam

from llm_decide.application.ports import Completion, CompletionRequest, ProviderError
from llm_decide.domain.outcome import FailureKind, Usage

if TYPE_CHECKING:
    from opentelemetry.trace import TracerProvider

Effort = Literal["low", "medium", "high", "xhigh", "max"]
DEFAULT_MIN_OUTPUT_TOKENS = 1024


def _failure_kind(exc: anthropic.AnthropicError) -> FailureKind:
    match exc:
        case anthropic.APITimeoutError():  # a subclass of APIConnectionError: match it first
            return FailureKind.TIMEOUT
        case anthropic.APIConnectionError():
            return FailureKind.CONNECTION_ERROR
        case anthropic.RateLimitError():
            return FailureKind.RATE_LIMITED
        case (
            anthropic.BadRequestError()
            | anthropic.NotFoundError()
            | anthropic.UnprocessableEntityError()
        ):
            return FailureKind.INVALID_REQUEST
        case _:
            return FailureKind.PROVIDER_ERROR


class AnthropicMessagesProvider:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        effort: Effort | None = None,
        min_output_tokens: int = DEFAULT_MIN_OUTPUT_TOKENS,
        client: AsyncAnthropic | None = None,
        max_retries: int = 2,
    ) -> None:
        if min_output_tokens < 1:
            raise ValueError("min_output_tokens must be at least 1")
        self._client = client or AsyncAnthropic(
            base_url=base_url, api_key=api_key, max_retries=max_retries
        )
        self._effort: Effort | None = effort
        self._min_output_tokens = min_output_tokens

    @property
    def name(self) -> str:
        return "anthropic"

    def with_tracer_provider(self, tracer_provider: TracerProvider) -> AnthropicMessagesProvider:
        """A copy whose SDK client sends its own GenAI spans to `tracer_provider`.

        The SDK records the request as sent (model, the raised `max_tokens`, effort) and the
        response usage, without prompt or completion text unless its content mode is switched on.
        """
        return AnthropicMessagesProvider(
            effort=self._effort,
            min_output_tokens=self._min_output_tokens,
            client=self._client.with_options(open_telemetry={"tracer_provider": tracer_provider}),
        )

    @property
    def supports_logprobs(self) -> bool:
        return False

    async def complete(self, request: CompletionRequest) -> Completion:
        system = "\n\n".join(m.content for m in request.messages if m.role == "system")
        messages: list[MessageParam] = [
            {"role": "user", "content": m.content} for m in request.messages if m.role == "user"
        ]
        output_config: OutputConfigParam | anthropic.Omit = (
            {"effort": self._effort} if self._effort else anthropic.omit
        )
        try:
            message = await self._client.messages.create(
                model=request.model,
                max_tokens=max(request.max_tokens, self._min_output_tokens),
                system=system or anthropic.omit,
                messages=messages,
                output_config=output_config,
            )
        except anthropic.AnthropicError as exc:
            raise ProviderError(_failure_kind(exc), str(exc)) from exc

        if message.stop_reason == "refusal":
            category = message.stop_details.category if message.stop_details else None
            raise ProviderError(
                FailureKind.PROVIDER_ERROR, f"the model declined (category: {category})"
            )
        text = "".join(block.text for block in message.content if block.type == "text")
        u = message.usage
        cache_read = u.cache_read_input_tokens or 0
        cache_write = u.cache_creation_input_tokens or 0
        usage = Usage(
            requests=1,
            # `input_tokens` excludes cache reads and writes; count every prompt token, as the
            # other adapters do, and report the cache reads separately.
            input_tokens=u.input_tokens + cache_read + cache_write,
            output_tokens=u.output_tokens,
            cached_tokens=cache_read,
        )
        return Completion(text=text.strip(), usage=usage)
