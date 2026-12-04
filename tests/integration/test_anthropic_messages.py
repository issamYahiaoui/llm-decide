"""The Anthropic adapter against scripted HTTP responses (no network, no key).

The SDK gets a mock transport through its own `http_client` option; the CLI test serves the same
scripted responses from a local HTTP server and points `LLM_DECIDE_BASE_URL` at it.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx2
import pytest
from anthropic import AsyncAnthropic

from llm_decide import DecideOptions, Decider, Decision, DecisionFailure, FailureKind, YesNo
from llm_decide.adapters.anthropic_messages import AnthropicMessagesProvider
from llm_decide.cli import main

Q = YesNo(id="pos", text="Is it positive?")


def message(
    text: str, *, stop_reason: str = "end_turn", thinking: bool = True, **extra: Any
) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    if thinking:  # current models return a (possibly empty) thinking block before the answer
        content.append({"type": "thinking", "thinking": "", "signature": "sig"})
    if text:
        content.append({"type": "text", "text": text})
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-test",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 10,
            "output_tokens": 40,
            "cache_read_input_tokens": 32,
            "cache_creation_input_tokens": 8,
        },
        **extra,
    }


class Script:
    """Answers each request with the next scripted (status, body), repeating the last one."""

    def __init__(self, *responses: tuple[int, dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self._lock = threading.Lock()

    def next(self, body: bytes, headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
        with self._lock:
            self.requests.append(json.loads(body))
            self.headers.append(headers)
            index = min(len(self.requests), len(self.responses)) - 1
            return self.responses[index]

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        status, body = self.next(request.content, dict(request.headers))
        return httpx2.Response(status, json=body)


def provider(script: Script, **kwargs: Any) -> AnthropicMessagesProvider:
    client = AsyncAnthropic(
        base_url="https://gateway.test",
        api_key="test-key",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(script)),
    )
    return AnthropicMessagesProvider(client=client, **kwargs)


async def test_auto_method_samples_and_parses_text_blocks() -> None:
    script = Script(
        (200, message("yes")), (200, message("Yes")), (200, message("no")), (200, message("yes"))
    )
    outcome = await Decider(provider(script), "claude-test", DecideOptions(samples=4)).decide(
        Q, "great"
    )
    assert isinstance(outcome, Decision)
    assert outcome.distribution.method == "sampling"
    assert outcome.distribution.samples == 4
    assert outcome.distribution.p("yes") == pytest.approx(0.75)
    assert outcome.usage.requests == 4
    assert outcome.usage.input_tokens == 4 * (10 + 32 + 8)
    assert outcome.usage.cached_tokens == 4 * 32


async def test_request_shape() -> None:
    script = Script((200, message("no")))
    p = provider(script, effort="low", min_output_tokens=512)
    await Decider(p, "claude-test", DecideOptions(samples=1, seed=7)).decide(Q, "meh")
    sent = script.requests[0]
    assert sent["model"] == "claude-test"
    assert sent["max_tokens"] == 512  # the sampling path asks for 3; the floor leaves room
    assert sent["output_config"] == {"effort": "low"}
    assert "Valid answer keys: yes, no." in sent["system"]
    assert [m["role"] for m in sent["messages"]] == ["user"]
    assert "Input:\nmeh" in sent["messages"][0]["content"]
    # the API takes no sampling parameters and has no seed
    assert not {"temperature", "top_p", "top_k", "seed"} & sent.keys()
    assert script.headers[0]["authorization"] == "Bearer test-key"
    assert script.headers[0]["anthropic-version"] == "2026-10-21"


async def test_effort_left_out_by_default() -> None:
    script = Script((200, message("yes")))
    await Decider(provider(script), "m", DecideOptions(samples=1)).decide(Q, "x")
    assert "output_config" not in script.requests[0]
    assert script.requests[0]["max_tokens"] == 1024


async def test_logprobs_method_reports_no_valid_answer() -> None:
    script = Script((200, message("yes")))
    outcome = await Decider(provider(script), "m", DecideOptions(method="logprobs")).decide(Q, "x")
    assert isinstance(outcome, DecisionFailure)
    assert outcome.kind is FailureKind.NO_VALID_ANSWER


async def test_refusal_is_a_failed_sample_not_an_answer() -> None:
    refusal = message(
        "",
        stop_reason="refusal",
        stop_details={"type": "refusal", "category": "cyber", "explanation": None},
    )
    script = Script((200, refusal), (200, message("no")))
    outcome = await Decider(provider(script), "m", DecideOptions(samples=2)).decide(Q, "x")
    assert isinstance(outcome, Decision)
    assert outcome.distribution.samples == 1
    assert outcome.distribution.p("no") == pytest.approx(1.0)

    only_refusals = Script((200, refusal))
    failed = await Decider(provider(only_refusals), "m", DecideOptions(samples=2)).decide(Q, "x")
    assert isinstance(failed, DecisionFailure)
    assert failed.kind is FailureKind.PROVIDER_ERROR
    assert "declined (category: cyber)" in failed.message


async def test_answer_cut_off_by_thinking_is_not_a_valid_answer() -> None:
    script = Script((200, message("", stop_reason="max_tokens")))
    outcome = await Decider(provider(script), "m", DecideOptions(samples=2)).decide(Q, "x")
    assert isinstance(outcome, DecisionFailure)
    assert outcome.kind is FailureKind.NO_VALID_ANSWER


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (429, FailureKind.RATE_LIMITED),
        (400, FailureKind.INVALID_REQUEST),
        (404, FailureKind.INVALID_REQUEST),
        (500, FailureKind.PROVIDER_ERROR),
        (529, FailureKind.PROVIDER_ERROR),
    ],
)
async def test_http_errors_map_to_failure_kinds(status: int, kind: FailureKind) -> None:
    body = {"type": "error", "error": {"type": "x", "message": "nope"}}
    outcome = await Decider(provider(Script((status, body))), "m", DecideOptions(samples=2)).decide(
        Q, "x"
    )
    assert isinstance(outcome, DecisionFailure)
    assert outcome.kind is kind


def test_min_output_tokens_must_be_positive() -> None:
    with pytest.raises(ValueError, match="min_output_tokens"):
        AnthropicMessagesProvider(api_key="k", min_output_tokens=0)


@pytest.fixture
def server() -> Iterator[tuple[str, Script]]:
    script = Script((200, message("yes")), (200, message("no")), (200, message("yes")))

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            status, reply = script.next(body, {k.lower(): v for k, v in self.headers.items()})
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", script
    httpd.shutdown()
    thread.join()


def test_cli_provider_anthropic(
    server: tuple[str, Script],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url, script = server
    monkeypatch.chdir(tmp_path)
    for var in ("LLM_DECIDE_PROVIDER", "LLM_DECIDE_MODEL", "OTEL_EXPORTER_OTLP_ENDPOINT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LLM_DECIDE_BASE_URL", url)
    monkeypatch.setenv("LLM_DECIDE_API_KEY", "test-key")
    monkeypatch.setenv("LLM_DECIDE_EFFORT", "low")
    code = main(
        [
            "ask",
            "Works well.",
            "--yes-no",
            "Is this review positive?",
            "--provider",
            "anthropic",
            "--model",
            "claude-test",
            "--samples",
            "3",
            "--concurrency",
            "1",
            "--json",
        ]
    )
    data = json.loads(capsys.readouterr().out)
    assert code == 0
    assert data["distribution"]["method"] == "sampling"
    assert data["distribution"]["samples"] == 3
    assert data["distribution"]["probabilities"]["yes"] == pytest.approx(2 / 3)
    assert len(script.requests) == 3
    assert all(r["output_config"] == {"effort": "low"} for r in script.requests)
    assert script.headers[0]["authorization"] == "Bearer test-key"
