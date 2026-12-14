"""Typed results. A decision call never raises: it returns a Decision or a DecisionFailure."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict

from llm_decide.domain.distribution import Distribution


class Usage(BaseModel):
    model_config = ConfigDict(frozen=True)

    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            requests=self.requests + other.requests,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
        )


class QuestionRef(BaseModel):
    """Which question, from which question set version, produced a result."""

    model_config = ConfigDict(frozen=True)

    question_id: str
    question_set: str | None = None
    version: str | None = None
    fingerprint: str | None = None


class FailureKind(StrEnum):
    TIMEOUT = "timeout"
    RATE_LIMITED = "rate_limited"
    PROVIDER_ERROR = "provider_error"
    CONNECTION_ERROR = "connection_error"
    NO_VALID_ANSWER = "no_valid_answer"
    INVALID_REQUEST = "invalid_request"
    BUDGET_EXCEEDED = "budget_exceeded"  # the batch's token budget was spent before it started
    UNEXPECTED = "unexpected"


class Decision(BaseModel):
    model_config = ConfigDict(frozen=True)

    ok: Literal[True] = True
    ref: QuestionRef
    model: str
    distribution: Distribution
    answer: str
    answer_label: str
    usage: Usage
    duration_ms: float
    cached: bool = False  # served from a decision cache: no provider request, zero usage


class DecisionFailure(BaseModel):
    model_config = ConfigDict(frozen=True)

    ok: Literal[False] = False
    ref: QuestionRef
    model: str
    kind: FailureKind
    message: str
    usage: Usage
    duration_ms: float


Outcome = Decision | DecisionFailure
