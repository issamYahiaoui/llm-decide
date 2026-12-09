"""Score each option's full label through an OpenAI-compatible Completions endpoint.

The request sends one prompt per option (the question, then the label) with `echo` on,
`max_tokens=0` and `logprobs=1`, so the server returns the log-probability of every prompt
token and generates nothing. The label's tokens are the ones after the shared prefix.

vLLM's OpenAI-compatible server supports this. llama.cpp's server rejects `echo` on
`/v1/completions` and has no other way to return prompt log-probabilities, so it cannot be used
here. Installed with the `openai` extra: `pip install "llm-decide[openai]"`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import openai
from openai import AsyncOpenAI
from openai.types import CompletionChoice

from llm_decide.adapters.openai_chat import failure_kind
from llm_decide.application.ports import ContinuationScores, ProviderError, ScoreRequest
from llm_decide.domain.outcome import FailureKind, Usage


def continuation_logprob(choice: CompletionChoice, prefix_chars: int) -> float:
    """Sum the log-probabilities of the tokens that end after the first `prefix_chars` characters.

    A token that straddles the boundary (prefix text and label text merged into one token) is
    counted with the label: its probability is part of the label's likelihood.
    """
    lp = choice.logprobs
    if lp is None or lp.text_offset is None or lp.token_logprobs is None:
        raise ProviderError(
            FailureKind.PROVIDER_ERROR,
            "no prompt log-probabilities in the response: the endpoint must support echo",
        )
    offsets: Sequence[int] = lp.text_offset
    # typed as floats, but the first prompt token has no log-probability and arrives as null
    values: Sequence[float | None] = cast("list[float | None]", lp.token_logprobs)
    if len(offsets) != len(values):
        raise ProviderError(FailureKind.PROVIDER_ERROR, "text_offset and token_logprobs differ")
    total = 0.0
    counted = 0
    for i, value in enumerate(values):
        ends_after_prefix = i == len(values) - 1 or offsets[i + 1] > prefix_chars
        if not ends_after_prefix:
            continue
        if value is None:
            raise ProviderError(FailureKind.PROVIDER_ERROR, "a label token has no log-probability")
        total += value
        counted += 1
    if counted == 0:
        raise ProviderError(FailureKind.PROVIDER_ERROR, "no label tokens in the echoed prompt")
    return total


class OpenAICompletionsScorer:
    """A `LabelScorer` over `/v1/completions` (contract C4: base URL + key)."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        client: AsyncOpenAI | None = None,
        max_retries: int = 2,
    ) -> None:
        self._client = client or AsyncOpenAI(
            base_url=base_url, api_key=api_key, max_retries=max_retries
        )

    async def score(self, request: ScoreRequest) -> ContinuationScores:
        prompts = [request.prompt + c for c in request.continuations]
        try:
            response = await self._client.completions.create(
                model=request.model,
                prompt=prompts,
                echo=True,
                logprobs=1,
                max_tokens=0,
                temperature=0.0,
            )
        except openai.OpenAIError as exc:
            raise ProviderError(failure_kind(exc), str(exc)) from exc

        choices = sorted(response.choices, key=lambda c: c.index)
        if [c.index for c in choices] != list(range(len(prompts))):
            raise ProviderError(
                FailureKind.PROVIDER_ERROR,
                f"expected {len(prompts)} choices, one per option, got {len(choices)}",
            )
        prefix = len(request.prompt)
        u = response.usage
        return ContinuationScores(
            logprobs=tuple(continuation_logprob(c, prefix) for c in choices),
            usage=Usage(
                requests=1,
                input_tokens=u.prompt_tokens if u else 0,
                output_tokens=u.completion_tokens if u else 0,
            ),
        )
