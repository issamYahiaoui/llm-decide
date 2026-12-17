"""Structured JSON logs from the CLI: one object per line, joined to the run's trace."""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from llm_decide import FailureKind, FakeProvider, Scripted
from llm_decide.adapters.files import load_fixtures
from llm_decide.adapters.json_logs import LoggedProvider, configure_logging, remove_logging
from llm_decide.adapters.otel import Telemetry
from llm_decide.application.ports import CompletionRequest, ProviderError
from llm_decide.cli import main
from llm_decide.domain.prompt import Message

CALIBRATE = ["calibrate", "fixtures/calibration.jsonl", "--set", "questions/reviews.toml"]


@pytest.fixture
def workdir(tmp_path: Path, root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    shutil.copytree(root / "questions", tmp_path / "questions")
    shutil.copytree(root / "fixtures", tmp_path / "fixtures")
    monkeypatch.chdir(tmp_path)
    for var in (
        "LLM_DECIDE_PROVIDER",
        "LLM_DECIDE_MODEL",
        "LLM_DECIDE_API_KEY",
        "LLM_DECIDE_LOG_LEVEL",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    ):
        monkeypatch.delenv(var, raising=False)
    return tmp_path


@pytest.fixture
def spans(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    """Telemetry on, exported to memory instead of a collector."""
    exporter = InMemorySpanExporter()
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector.test:4318")
    telemetry = Telemetry.from_env(
        span_exporter=exporter,
        log_exporter=InMemoryLogRecordExporter(),
        metric_reader=InMemoryMetricReader(),
    )

    def from_env(cls: type[Telemetry]) -> Telemetry | None:
        return telemetry

    monkeypatch.setattr(Telemetry, "from_env", classmethod(from_env))
    return exporter


def json_lines(stderr: str) -> list[dict[str, Any]]:
    """Every stderr line, parsed; fails on the first line that is not a JSON object."""
    lines = [json.loads(line) for line in stderr.splitlines()]
    assert all(isinstance(line, dict) for line in lines)
    return lines


def test_every_log_line_is_json_with_the_run_trace_id(
    workdir: Path, spans: InMemorySpanExporter, capsys: pytest.CaptureFixture[str]
) -> None:
    out = workdir / "run.json"
    assert main([*CALIBRATE, "--log-level", "info", "--json", str(out)]) == 0
    lines = json_lines(capsys.readouterr().err)

    (run,) = [s for s in spans.get_finished_spans() if s.name == "llm-decide calibrate"]
    assert run.context is not None
    trace_id = format(run.context.trace_id, "032x")
    assert lines
    assert all(line["trace_id"] == trace_id for line in lines)

    events = [line["event"] for line in lines]
    requests = json.loads(out.read_text())["usage"]["requests"]
    assert events[0] == "run.start"
    assert events[-1] == "run.end"
    assert events.count("provider.request") == requests > 0
    assert events.count("calibration.result") == 1
    request = next(line for line in lines if line["event"] == "provider.request")
    assert request["gen_ai.request.model"] == "fake-1"
    assert request["gen_ai.provider.name"] == "fake"
    assert request["gen_ai.usage.input_tokens"] > 0
    assert lines[-1]["process.exit.code"] == 0


def test_no_subject_or_completion_reaches_the_logs(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([*CALIBRATE, "--log-level", "debug"]) == 0
    err = capsys.readouterr().err
    assert err
    for fixture in load_fixtures(workdir / "fixtures" / "calibration.jsonl"):
        assert fixture.subject not in err


def test_without_telemetry_lines_are_json_and_carry_no_trace_id(
    workdir: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_DECIDE_LOG_LEVEL", "info")
    assert main(["lock", "--check", "questions/reviews.toml"]) == 0
    lines = json_lines(capsys.readouterr().err)
    assert [line["event"] for line in lines] == ["run.start", "run.end"]
    assert all("trace_id" not in line for line in lines)


def test_logs_are_off_by_default(workdir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(CALIBRATE) == 0
    assert capsys.readouterr().err == ""


def test_a_handled_error_is_logged_with_its_type(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["calibrate", "missing.jsonl", "--set", "questions/reviews.toml", "--log-level", "info"]
    )
    assert code == 2
    err = capsys.readouterr().err
    log_lines = [json.loads(line) for line in err.splitlines() if line.startswith("{")]
    (error,) = [line for line in log_lines if line["event"] == "run.error"]
    assert error["level"] == "error"
    assert error["error.type"] == "FileNotFoundError"
    assert log_lines[-1]["process.exit.code"] == 2


async def test_a_failed_request_is_a_warning_with_the_failure_kind() -> None:
    stream = io.StringIO()
    handler = configure_logging("info", stream)
    provider = LoggedProvider(FakeProvider({"boom": Scripted(error=FailureKind.RATE_LIMITED)}))
    request = CompletionRequest(
        model="fake-1",
        messages=(Message(role="user", content="boom"),),
        max_tokens=1,
        temperature=0,
    )
    try:
        with pytest.raises(ProviderError):
            await provider.complete(request)
    finally:
        remove_logging(handler)
    (line,) = json_lines(stream.getvalue())
    assert line["level"] == "warning"
    assert line["error.type"] == "rate_limited"
    assert "boom" not in stream.getvalue()
