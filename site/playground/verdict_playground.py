"""The playground's bridge to llm-decide. Runs in the browser under Pyodide, and in pytest.

The page cannot call a model, so the visitor supplies what a provider would have returned: the
first token's log-probabilities and/or a list of sampled answers. `RecordedProvider` replays them
through the `ChatProvider` port, and everything after that is the library's own code: prompt
rendering, the log-probability and sampling paths, the auto fallback, Wilson intervals and typed
failures. Nothing typed here leaves the browser.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from llm_decide import (
    Completion,
    CompletionRequest,
    DecideOptions,
    Decider,
    Decision,
    FailureKind,
    OneOf,
    ProviderError,
    Scale,
    YesNo,
)
from llm_decide.domain.prompt import render

MAX_SAMPLES = 1000  # DecideOptions.samples allows up to 1000
MAX_TEXT = 4000
_COUNTED = re.compile(r"^(\d+)\s*[x\u00d7*]\s*(.*)$")  # 11 x B, 11 \u00d7 B, 11*B


class PlaygroundError(Exception):
    """Input the playground cannot run, with a message meant for the visitor."""


class RecordedProvider:
    """Replays recorded responses: one log-probability response, then sampled answers in order."""

    def __init__(self, logprobs: dict[str, float] | None, samples: tuple[str, ...]) -> None:
        self._logprobs = logprobs or None
        self._samples = samples
        self._next = 0

    @property
    def name(self) -> str:
        return "recorded"

    @property
    def supports_logprobs(self) -> bool:
        return self._logprobs is not None

    async def complete(self, request: CompletionRequest) -> Completion:
        if request.top_logprobs is not None and self._logprobs is not None:
            logprobs = self._logprobs
            top = max(logprobs, key=lambda k: logprobs[k])
            return Completion(text=top, first_token_logprobs=logprobs)
        if not self._samples:
            raise ProviderError(
                FailureKind.PROVIDER_ERROR,
                "no sampled answers recorded: add some under Sampled answers",
            )
        text = self._samples[self._next % len(self._samples)]
        self._next += 1
        return Completion(text=text)


class QuestionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["yes_no", "one_of", "scale"]
    text: str = Field(min_length=1, max_length=MAX_TEXT)
    options: tuple[str, ...] = ()
    low: int = 1
    high: int = 5

    @field_validator("options")
    @classmethod
    def _drop_blank_options(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(o.strip() for o in value if o.strip())

    def build(self) -> YesNo | OneOf | Scale:
        match self.kind:
            case "yes_no":
                return YesNo(id="q", text=self.text)
            case "one_of":
                return OneOf(id="q", text=self.text, options=self.options)
            case "scale":
                return Scale(id="q", text=self.text, low=self.low, high=self.high)


class PlaygroundInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: QuestionInput
    subject: str = Field(max_length=MAX_TEXT)
    logprobs: str = Field(default="", max_length=MAX_TEXT)
    samples: str = Field(default="", max_length=MAX_TEXT)
    method: Literal["auto", "logprobs", "sampling"] = "auto"
    threshold: float = Field(default=0.7, ge=0.0, le=1.0)


class _Logprobs(BaseModel):
    alternatives: dict[str, float] = Field(max_length=20)

    @field_validator("alternatives")
    @classmethod
    def _are_logprobs(cls, value: dict[str, float]) -> dict[str, float]:
        bad = [token for token, lp in value.items() if lp > 0]
        if bad:
            raise ValueError(f"a log-probability is 0 or less; {bad[0]!r} is above 0")
        return value


def parse_logprobs(text: str) -> dict[str, float] | None:
    """A JSON object of token -> log-probability, as a provider returns for the first token."""
    if not text.strip():
        return None
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        message = f"Log-probabilities: not valid JSON ({exc.msg}, line {exc.lineno})"
        raise PlaygroundError(message) from exc
    try:
        return _Logprobs(alternatives=raw).alternatives
    except ValidationError as exc:
        raise PlaygroundError("Log-probabilities: " + _first_error(exc)) from exc


def parse_samples(text: str) -> tuple[str, ...]:
    """One sampled answer per line; `11 x B` stands for eleven lines of `B`."""
    samples: list[str] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        counted = _COUNTED.match(line.strip())
        count, answer = (int(counted[1]), counted[2]) if counted else (1, line.strip())
        samples.extend([answer] * count)
        if len(samples) > MAX_SAMPLES:
            raise PlaygroundError(f"Sampled answers: at most {MAX_SAMPLES} in total")
    return tuple(samples)


def _first_error(exc: ValidationError) -> str:
    err = exc.errors()[0]
    where = ".".join(str(p) for p in err["loc"] if not isinstance(p, int))
    return f"{where}: {err['msg']}" if where else err["msg"]


async def decide(payload: dict[str, Any]) -> dict[str, Any]:
    """Run one decision. Returns a JSON-ready dict; bad input comes back as `{"error": ...}`."""
    try:
        data = PlaygroundInput.model_validate(payload)
        question = data.question.build()
        logprobs = parse_logprobs(data.logprobs)
        samples = parse_samples(data.samples)
    except ValidationError as exc:
        return {"error": _first_error(exc)}
    except PlaygroundError as exc:
        return {"error": str(exc)}

    options = DecideOptions(method=data.method, samples=max(1, len(samples)), seed=0)
    provider = RecordedProvider(logprobs, samples)
    outcome = await Decider(provider, "recorded", options).decide(question, data.subject)
    verdict: dict[str, Any]
    if isinstance(outcome, Decision):
        confidence = outcome.distribution.p(outcome.answer)
        verdict = {
            "state": "answer" if confidence >= data.threshold else "abstain",
            "answer": outcome.answer,
            "label": outcome.answer_label,
            "confidence": confidence,
            "threshold": data.threshold,
        }
    else:
        verdict = {"state": "failure", "kind": outcome.kind.value, "message": outcome.message}
    return {
        "verdict": verdict,
        "keys": dict(zip(question.keys(), question.labels(), strict=True)),
        "outcome": outcome.model_dump(mode="json"),
        "prompt": [m.model_dump(mode="json") for m in render(question, data.subject)],
    }


async def run(payload_json: str) -> str:
    """Entry point for the page: JSON in, JSON out."""
    return json.dumps(await decide(json.loads(payload_json)))
