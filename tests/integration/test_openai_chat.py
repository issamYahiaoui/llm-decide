"""The OpenAI-compatible adapter against scripted HTTP responses (no network, no key)."""

from __future__ import annotations

import json
import math
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI

from llm_decide import DecideOptions, Decider, Decision, DecisionFailure, FailureKind, YesNo
from llm_decide.adapters.openai_chat import OpenAIChatProvider

Q = YesNo(id="pos", text="Is it positive?")


def completion(content: str, top: dict[str, float] | None = None) -> dict[str, Any]:
    logprobs = None
    if top is not None:
        first = max(top, key=lambda k: top[k])
        logprobs = {
            "content": [
                {
                    "token": first,
                    "logprob": top[first],
                    "bytes": None,
                    "top_logprobs": [
                        {"token": t, "logprob": lp, "bytes": None} for t, lp in top.items()
                    ],
                }
            ]
        }
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-test",
        "choices": [
            {
                "index": 0,
                "finish_reason": "length",
                "message": {"role": "assistant", "content": content},
                "logprobs": logprobs,
            }
        ],
        "usage": {
            "prompt_tokens": 50,
            "completion_tokens": 1,
            "total_tokens": 51,
            "prompt_tokens_details": {"cached_tokens": 32},
        },
    }


class Recorder:
    def __init__(self, status: int, body: dict[str, Any]) -> None:
        self.status = status
        self.body = body
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        return httpx2.Response(self.status, json=self.body)


def provider(recorder: Recorder, **kwargs: Any) -> OpenAIChatProvider:
    client = AsyncOpenAI(
        base_url="https://gateway.test/v1",
        api_key="test-key",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(recorder)),
    )
    return OpenAIChatProvider(client=client, **kwargs)


async def test_logprob_request_and_parsing() -> None:
    rec = Recorder(200, completion("Yes", {"Yes": math.log(0.7), "No": math.log(0.2)}))
    outcome = await Decider(provider(rec), "gpt-test").decide(Q, "great")
    assert isinstance(outcome, Decision)
    assert outcome.distribution.p("yes") == pytest.approx(0.7 / 0.9)
    assert outcome.usage.cached_tokens == 32
    sent = rec.requests[0]
    assert sent["logprobs"] is True
    assert sent["top_logprobs"] == 20
    assert sent["max_completion_tokens"] == 1
    assert "max_tokens" not in sent


async def test_sampling_when_endpoint_has_no_logprobs() -> None:
    rec = Recorder(200, completion("no"))
    p = provider(rec, supports_logprobs=False, max_tokens_param="max_tokens")
    outcome = await Decider(p, "m", DecideOptions(samples=3, seed=1)).decide(Q, "meh")
    assert isinstance(outcome, Decision)
    assert outcome.distribution.method == "sampling"
    assert [r["seed"] for r in rec.requests] == [1, 2, 3]
    assert all("logprobs" not in r and r["max_tokens"] == 3 for r in rec.requests)


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (429, FailureKind.RATE_LIMITED),
        (400, FailureKind.INVALID_REQUEST),
        (500, FailureKind.PROVIDER_ERROR),
    ],
)
async def test_http_errors_map_to_failure_kinds(status: int, kind: FailureKind) -> None:
    rec = Recorder(status, {"error": {"message": "nope", "type": "x"}})
    outcome = await Decider(provider(rec), "m").decide(Q, "x")
    assert isinstance(outcome, DecisionFailure)
    assert outcome.kind is kind
