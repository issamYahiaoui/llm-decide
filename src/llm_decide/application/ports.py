"""The provider port. Every model call in the library goes through `ChatProvider`."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from llm_decide.domain.outcome import Decision, FailureKind, Usage
from llm_decide.domain.prompt import Message


class CompletionRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    messages: tuple[Message, ...]
    max_tokens: int = Field(ge=1)
    temperature: float = Field(ge=0.0, le=2.0)
    top_logprobs: int | None = Field(
        default=None, ge=1, le=20, description="ask for alternatives at the first token"
    )
    seed: int | None = None


class Completion(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    first_token_logprobs: dict[str, float] | None = Field(
        default=None, description="token -> logprob for the first generated position"
    )
    usage: Usage = Usage(requests=1)


class ProviderError(Exception):
    """Raised by adapters, caught by the use case and turned into a DecisionFailure."""

    def __init__(self, kind: FailureKind, message: str) -> None:
        super().__init__(message)
        self.kind = kind


class ScoreRequest(BaseModel):
    """Score each continuation as the text that follows `prompt` (no generation)."""

    model_config = ConfigDict(frozen=True)

    model: str
    prompt: str = Field(min_length=1)
    continuations: tuple[str, ...] = Field(min_length=1)


class ContinuationScores(BaseModel):
    model_config = ConfigDict(frozen=True)

    logprobs: tuple[float, ...] = Field(
        description="summed log-probability of each continuation's tokens, in request order"
    )
    usage: Usage = Usage(requests=1)


class LabelScorer(Protocol):
    """Optional port for providers that return log-probabilities of prompt tokens."""

    async def score(self, request: ScoreRequest) -> ContinuationScores:
        """Return one summed log-probability per continuation or raise ProviderError."""
        ...


class ChatProvider(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def supports_logprobs(self) -> bool: ...

    async def complete(self, request: CompletionRequest) -> Completion:
        """Return one completion or raise ProviderError."""
        ...


class DecisionCache(Protocol):
    """Optional port: stores successful decisions by key so a repeated run pays nothing.

    `get` returns None for a missing or unreadable entry; it never raises for a bad entry.
    """

    def get(self, key: str) -> Decision | None: ...

    def put(self, key: str, decision: Decision) -> None: ...
