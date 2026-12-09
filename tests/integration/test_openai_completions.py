"""The Completions label scorer against scripted vLLM-shaped HTTP responses (no network, no key)."""

from __future__ import annotations

import json
import math
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI

from llm_decide import (
    DecideOptions,
    Decider,
    Decision,
    DecisionFailure,
    FailureKind,
    FakeProvider,
    OneOf,
    ScoreRequest,
)
from llm_decide.adapters.openai_completions import OpenAICompletionsScorer

Q = OneOf(id="topic", text="Topic?", options=("billing dispute", "shipping delay"))


def echoed(index: int, tokens: list[tuple[str, float | None]]) -> dict[str, Any]:
    """One echoed choice: the prompt's tokens with their offsets and log-probabilities."""
    offsets: list[int] = []
    at = 0
    for text, _ in tokens:
        offsets.append(at)
        at += len(text)
    return {
        "index": index,
        "text": "".join(t for t, _ in tokens),
        "finish_reason": "length",
        "logprobs": {
            "tokens": [t for t, _ in tokens],
            "token_logprobs": [lp for _, lp in tokens],
            "text_offset": offsets,
            "top_logprobs": [None if lp is None else {t: lp} for t, lp in tokens],
        },
    }


def response(choices: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": "cmpl-1",
        "object": "text_completion",
        "created": 0,
        "model": "qwen-test",
        "choices": choices,
        "usage": {"prompt_tokens": 120, "completion_tokens": 0, "total_tokens": 120},
    }


class Recorder:
    def __init__(self, status: int, body: dict[str, Any] | None = None) -> None:
        self.status = status
        self.body = body
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        if self.body is None:  # echo the prompts back as a vLLM server would
            return httpx2.Response(self.status, json=vllm_like(self.requests[-1]["prompt"]))
        return httpx2.Response(self.status, json=self.body)


LABEL_SCORES = {" billing dispute": [-0.5, -0.25], " shipping delay": [-2.0, -1.0]}


def vllm_like(prompts: list[str]) -> dict[str, Any]:
    """Tokenise as prefix tokens (null for the first), then the label in two tokens."""
    choices: list[dict[str, Any]] = []
    for i, prompt in enumerate(prompts):
        label = next(lab for lab in LABEL_SCORES if prompt.endswith(lab))
        prefix = prompt[: -len(label)]
        head, tail = label[: len(label) // 2], label[len(label) // 2 :]
        a, b = LABEL_SCORES[label]
        tokens: list[tuple[str, float | None]] = [
            (prefix[:10], None),
            (prefix[10:], -3.0),
            (head, a),
            (tail, b),
        ]
        choices.append(echoed(i, tokens))
    return response(choices)


def scorer(recorder: Recorder) -> OpenAICompletionsScorer:
    client = AsyncOpenAI(
        base_url="http://vllm.test/v1",
        api_key="test-key",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(recorder)),
    )
    return OpenAICompletionsScorer(client=client)


async def decide(rec: Recorder) -> Decision | DecisionFailure:
    options = DecideOptions(method="likelihood")
    decider = Decider(FakeProvider(), "qwen-test", options, scorer=scorer(rec))
    return await decider.decide(Q, "I was charged twice.")


async def test_scores_every_label_in_one_echo_request() -> None:
    rec = Recorder(200)
    outcome = await decide(rec)
    assert isinstance(outcome, Decision)
    sent = rec.requests[0]
    assert sent["echo"] is True
    assert sent["max_tokens"] == 0
    assert sent["logprobs"] == 1
    assert [p.rsplit("Answer:", 1)[1] for p in sent["prompt"]] == [
        " billing dispute",
        " shipping delay",
    ]
    a, b = math.exp(-0.75), math.exp(-3.0)
    assert outcome.distribution.method == "likelihood"
    assert outcome.distribution.p("A") == pytest.approx(a / (a + b))
    assert outcome.answer_label == "billing dispute"
    assert outcome.usage.requests == 1
    assert outcome.usage.input_tokens == 120


async def test_a_token_straddling_the_boundary_counts_with_the_label() -> None:
    prompt = "Topic?\nAnswer:"
    # "Answer: billing" merged into one token across the prefix/label boundary
    tokens: list[tuple[str, float | None]] = [
        ("Topic?\n", None),
        ("Answer: billing", -0.4),
        (" dispute", -0.1),
    ]
    rec = Recorder(200, response([echoed(0, tokens)]))
    scores = await scorer(rec).score(
        ScoreRequest(model="m", prompt=prompt, continuations=(" billing dispute",))
    )
    assert scores.logprobs == pytest.approx((-0.5,))


async def test_responses_without_prompt_logprobs_fail_clearly() -> None:
    choice = {"index": 0, "text": "", "finish_reason": "length", "logprobs": None}
    rec = Recorder(200, response([choice, {**choice, "index": 1}]))
    outcome = await decide(rec)
    assert isinstance(outcome, DecisionFailure)
    assert outcome.kind is FailureKind.PROVIDER_ERROR
    assert "echo" in outcome.message


async def test_a_missing_choice_is_a_provider_error() -> None:
    rec = Recorder(200, response([echoed(0, [("x", None), (" billing dispute", -1.0)])]))
    outcome = await decide(rec)
    assert isinstance(outcome, DecisionFailure)
    assert outcome.kind is FailureKind.PROVIDER_ERROR
    assert "one per option" in outcome.message


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (429, FailureKind.RATE_LIMITED),
        (400, FailureKind.INVALID_REQUEST),
        (500, FailureKind.PROVIDER_ERROR),
    ],
)
async def test_http_errors_map_to_failure_kinds(status: int, kind: FailureKind) -> None:
    rec = Recorder(status, {"error": {"message": "echo is not supported", "type": "x"}})
    outcome = await decide(rec)
    assert isinstance(outcome, DecisionFailure)
    assert outcome.kind is kind
