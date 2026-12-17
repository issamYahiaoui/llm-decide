"""The OpenTelemetry adapter against in-memory exporters (no collector, no network, no key)."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import httpx2
import pytest
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI
from opentelemetry import trace
from opentelemetry.sdk._logs import ReadableLogRecord
from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace import TracerProvider as SdkTracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from llm_decide import (
    DecideOptions,
    Decider,
    Decision,
    DecisionFailure,
    FailureKind,
    FakeProvider,
    Scripted,
    YesNo,
)
from llm_decide import cli as cli_module
from llm_decide.adapters.anthropic_messages import AnthropicMessagesProvider
from llm_decide.adapters.files import load_fixtures, load_question_set
from llm_decide.adapters.openai_chat import OpenAIChatProvider
from llm_decide.adapters.otel import EVALUATION_EVENT, Telemetry, TracedProvider
from llm_decide.application.calibrate import calibrate
from llm_decide.cli import main

SECRET_SUBJECT = "The hinge squeaks but the lid seals tight"
Q = YesNo(id="pos", text="Is this review positive about the product?")
ON = {"OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector.test:4318"}


class Captured:
    def __init__(self) -> None:
        self.spans = InMemorySpanExporter()
        self.logs = InMemoryLogRecordExporter()
        self.metrics = InMemoryMetricReader()

    def telemetry(self) -> Telemetry:
        telemetry = Telemetry.from_env(
            ON, span_exporter=self.spans, log_exporter=self.logs, metric_reader=self.metrics
        )
        assert telemetry is not None
        return telemetry

    def finished_spans(self) -> tuple[ReadableSpan, ...]:
        return self.spans.get_finished_spans()

    def events(self) -> list[ReadableLogRecord]:
        return [r for r in self.logs.get_finished_logs() if r.log_record.event_name]

    def everything_recorded(self) -> str:
        """Every attribute, event and log body as text, to prove no prompt content leaks."""
        parts: list[Any] = []
        for span in self.finished_spans():
            parts += [span.name, dict(span.attributes or {})]
            parts += [dict(e.attributes or {}) for e in span.events]
        for record in self.logs.get_finished_logs():
            parts += [record.log_record.body, dict(record.log_record.attributes or {})]
        return json.dumps(parts, default=str)


@pytest.fixture
def captured() -> Captured:
    return Captured()


def attrs(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def test_no_endpoint_means_no_telemetry() -> None:
    assert Telemetry.from_env({}) is None
    assert Telemetry.from_env({"OTEL_SERVICE_NAME": "x"}) is None


async def test_one_chat_span_per_request_on_the_logprob_path(captured: Captured) -> None:
    telemetry = captured.telemetry()
    provider = telemetry.instrument(FakeProvider())
    assert isinstance(provider, TracedProvider)
    outcome = await Decider(provider, "fake-1").decide(Q, SECRET_SUBJECT)
    telemetry.shutdown()

    assert isinstance(outcome, Decision)
    (span,) = captured.finished_spans()
    assert span.name == "chat fake-1"
    assert span.kind == trace.SpanKind.CLIENT
    a = attrs(span)
    assert a["gen_ai.operation.name"] == "chat"
    assert a["gen_ai.provider.name"] == "fake"
    assert a["gen_ai.request.model"] == "fake-1"
    assert a["gen_ai.request.max_tokens"] == 1
    assert a["gen_ai.request.temperature"] == 0.0
    assert a["gen_ai.usage.input_tokens"] == outcome.usage.input_tokens
    assert a["gen_ai.usage.output_tokens"] == outcome.usage.output_tokens


async def test_sampling_emits_a_span_per_sample(captured: Captured) -> None:
    telemetry = captured.telemetry()
    provider = telemetry.instrument(FakeProvider(supports_logprobs=False))
    options = DecideOptions(samples=7, seed=3)
    outcome = await Decider(provider, "fake-1", options).decide(Q, SECRET_SUBJECT)
    telemetry.shutdown()

    assert isinstance(outcome, Decision)
    spans = captured.finished_spans()
    assert len(spans) == outcome.usage.requests == 7
    assert sorted(attrs(s)["gen_ai.request.seed"] for s in spans) == list(range(3, 10))


async def test_provider_failure_sets_error_type_to_the_failure_kind(captured: Captured) -> None:
    telemetry = captured.telemetry()
    fake = FakeProvider({"tight": Scripted(error=FailureKind.RATE_LIMITED)})
    outcome = await Decider(telemetry.instrument(fake), "fake-1").decide(Q, SECRET_SUBJECT)
    telemetry.shutdown()

    assert isinstance(outcome, DecisionFailure)
    (span,) = captured.finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert attrs(span)["error.type"] == "rate_limited"


async def test_openai_adapter_is_traced_by_the_official_instrumentation(
    captured: Captured,
) -> None:
    body = {
        "id": "chatcmpl-9",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-test-0001",
        "choices": [
            {
                "index": 0,
                "finish_reason": "length",
                "message": {"role": "assistant", "content": "Yes"},
                "logprobs": {
                    "content": [
                        {
                            "token": "Yes",
                            "logprob": math.log(0.8),
                            "bytes": None,
                            "top_logprobs": [
                                {"token": "Yes", "logprob": math.log(0.8), "bytes": None},
                                {"token": "No", "logprob": math.log(0.2), "bytes": None},
                            ],
                        }
                    ]
                },
            }
        ],
        "usage": {"prompt_tokens": 40, "completion_tokens": 1, "total_tokens": 41},
    }
    client = AsyncOpenAI(
        base_url="https://gateway.test/v1",
        api_key="test-key",
        max_retries=0,
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda _: httpx2.Response(200, json=body))
        ),
    )
    telemetry = captured.telemetry()
    provider = OpenAIChatProvider(client=client)
    try:
        assert telemetry.instrument(provider) is provider  # no second, hand-made span
        outcome = await Decider(provider, "gpt-test").decide(Q, SECRET_SUBJECT)
    finally:
        telemetry.shutdown()

    assert isinstance(outcome, Decision)
    (span,) = captured.finished_spans()
    assert span.name == "chat gpt-test"
    a = attrs(span)
    assert a["gen_ai.provider.name"] == "openai"
    assert a["gen_ai.response.model"] == "gpt-test-0001"
    assert a["gen_ai.usage.input_tokens"] == 40
    assert SECRET_SUBJECT not in captured.everything_recorded()
    assert Q.text not in captured.everything_recorded()


async def test_anthropic_adapter_is_traced_by_the_sdk_itself(captured: Captured) -> None:
    body = {
        "id": "msg_9",
        "type": "message",
        "role": "assistant",
        "model": "claude-test-0001",
        "content": [{"type": "text", "text": "yes"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 40, "output_tokens": 12},
    }
    client = AsyncAnthropic(
        base_url="https://gateway.test",
        api_key="test-key",
        max_retries=0,
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda _: httpx2.Response(200, json=body))
        ),
    )
    telemetry = captured.telemetry()
    traced = telemetry.instrument(AnthropicMessagesProvider(client=client, effort="low"))
    try:
        assert isinstance(traced, AnthropicMessagesProvider)  # no second, hand-made span
        options = DecideOptions(samples=3)
        outcome = await Decider(traced, "claude-test", options).decide(Q, SECRET_SUBJECT)
    finally:
        telemetry.shutdown()

    assert isinstance(outcome, Decision)
    spans = captured.finished_spans()
    assert len(spans) == 3
    a = attrs(spans[0])
    assert spans[0].name == "anthropic.messages.create"
    assert spans[0].kind == trace.SpanKind.CLIENT
    assert a["gen_ai.operation.name"] == "chat"
    assert a["gen_ai.provider.name"] == "anthropic"
    assert a["gen_ai.request.model"] == "claude-test"
    assert a["gen_ai.request.max_tokens"] == 1024  # as sent, not the 3 the use case asked for
    assert a["gen_ai.request.reasoning.level"] == "low"
    assert a["gen_ai.response.model"] == "claude-test-0001"
    assert a["gen_ai.usage.output_tokens"] == 12
    assert "gen_ai.request.temperature" not in a
    assert SECRET_SUBJECT not in captured.everything_recorded()
    assert Q.text not in captured.everything_recorded()


async def test_no_prompt_or_completion_text_is_recorded(captured: Captured) -> None:
    telemetry = captured.telemetry()
    fake = FakeProvider({"tight": Scripted(text="yes")}, supports_logprobs=False)
    options = DecideOptions(samples=3)
    await Decider(telemetry.instrument(fake), "fake-1", options).decide(Q, SECRET_SUBJECT)
    telemetry.shutdown()

    recorded = captured.everything_recorded()
    assert captured.finished_spans()
    assert SECRET_SUBJECT not in recorded
    assert Q.text not in recorded
    assert "gen_ai.input.messages" not in recorded
    assert "gen_ai.output.messages" not in recorded


async def test_calibration_metrics_become_evaluation_events(captured: Captured, root: Path) -> None:
    qs = load_question_set(root / "questions/reviews.toml")
    fixtures = load_fixtures(root / "fixtures/calibration.jsonl")
    script = {f.subject: f.scripted for f in fixtures if f.scripted is not None}
    run = await calibrate(Decider(FakeProvider(script), "fake-1"), qs, fixtures, "fake-1")
    telemetry = captured.telemetry()
    telemetry.record_calibration(run, "abc123")
    telemetry.shutdown()

    events = captured.events()
    assert {e.log_record.event_name for e in events} == {EVALUATION_EVENT}
    by_name = {
        str((e.log_record.attributes or {})["gen_ai.evaluation.name"]): dict(
            e.log_record.attributes or {}
        )
        for e in events
    }
    assert set(by_name) == {
        "llm_decide.calibration.ece",
        "llm_decide.calibration.max_calibration_error",
        "llm_decide.calibration.brier",
        "llm_decide.calibration.accuracy",
    }
    ece = by_name["llm_decide.calibration.ece"]
    assert ece["gen_ai.evaluation.score.value"] == pytest.approx(run.summary.ece)
    assert ece["vcs.ref.head.revision"] == "abc123"
    assert ece["gen_ai.request.model"] == run.model
    assert ece["llm_decide.question_set"] == run.question_set


@pytest.fixture
def workdir(tmp_path: Path, root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    shutil.copytree(root / "questions", tmp_path / "questions")
    shutil.copytree(root / "fixtures", tmp_path / "fixtures")
    monkeypatch.chdir(tmp_path)
    for var in ("LLM_DECIDE_PROVIDER", "LLM_DECIDE_MODEL", "LLM_DECIDE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    return tmp_path


def test_cli_calibrate_emits_spans_and_events_with_the_commit(
    workdir: Path, captured: Captured, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector.test:4318")
    monkeypatch.setenv("LLM_DECIDE_COMMIT", "feedbeef")
    telemetry = captured.telemetry()

    def from_env(cls: type[Telemetry]) -> Telemetry:
        return telemetry

    monkeypatch.setattr(Telemetry, "from_env", classmethod(from_env))
    out = workdir / "run.json"
    code = main(
        [
            "calibrate",
            "fixtures/calibration.jsonl",
            "--set",
            "questions/reviews.toml",
            "--json",
            str(out),
        ]
    )
    assert code == 0
    requests = json.loads(out.read_text())["usage"]["requests"]
    spans = captured.finished_spans()
    chats = [s for s in spans if s.name == "chat fake-1"]
    runs = [s for s in spans if s.name == "llm-decide calibrate"]
    assert len(chats) == requests > 0
    assert len(runs) == 1
    assert len(spans) == len(chats) + 1
    run = runs[0]
    assert run.context is not None
    assert run.parent is None
    assert (run.attributes or {})["process.exit.code"] == 0
    # one trace per run: every request span is a child of the run span
    assert all(s.parent is not None and s.parent.span_id == run.context.span_id for s in chats)
    events = captured.events()
    assert len(events) == 4
    assert all(
        (e.log_record.attributes or {})["vcs.ref.head.revision"] == "feedbeef" for e in events
    )


def test_cli_without_an_endpoint_builds_no_telemetry(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for var in ("OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
        monkeypatch.delenv(var, raising=False)

    def refuse(cls: type[Telemetry]) -> Telemetry:
        raise AssertionError("telemetry must stay off without an OTLP endpoint")

    monkeypatch.setattr(Telemetry, "from_env", classmethod(refuse))
    assert cli_module.make_telemetry() is None
    code = main(
        ["ask", SECRET_SUBJECT, "--set", "questions/reviews.toml", "--question", "positive"]
    )
    assert code == 0
    assert "%" in capsys.readouterr().out
    # nothing installed an SDK tracer provider globally, so nothing can be exported
    assert not isinstance(trace.get_tracer_provider(), SdkTracerProvider)
