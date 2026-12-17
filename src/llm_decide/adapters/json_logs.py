"""Structured logs: one JSON object per line, carrying the active OpenTelemetry trace id.

Off unless a level is set (`--log-level` or `LLM_DECIDE_LOG_LEVEL`), like telemetry. Lines go to
stderr so stdout stays the command's own output. When telemetry is on, the command runs inside one
`llm-decide {command}` span, so every line of a run carries the same `trace_id` as its spans and
can be joined to the trace in Grafana.

A log line never holds a prompt, a subject or a completion: only names, counts and timings.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import IO, Literal

from llm_decide.application.ports import ChatProvider, Completion, CompletionRequest, ProviderError

LOGGER_NAME = "llm_decide"
LogLevel = Literal["debug", "info", "warning", "error", "off"]
LOG_LEVELS: tuple[LogLevel, ...] = ("debug", "info", "warning", "error", "off")

# Attributes every `logging.LogRecord` has; anything else was passed through `extra=`.
_STANDARD_ATTRS = frozenset(vars(logging.makeLogRecord({}))) | {"message", "asctime"}


def _no_trace() -> tuple[str, str] | None:
    return None


def _otel_trace_ids() -> Callable[[], tuple[str, str] | None]:
    """Read ids from the current span when the `otel` extra is installed; otherwise none."""
    try:
        from opentelemetry import trace
    except ImportError:
        return _no_trace

    def current() -> tuple[str, str] | None:
        ctx = trace.get_current_span().get_span_context()
        if not ctx.is_valid:
            return None
        return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")

    return current


class JsonFormatter(logging.Formatter):
    """`{"time", "level", "logger", "event", ..., "trace_id", "span_id"}` on one line."""

    def __init__(self) -> None:
        super().__init__()
        self._trace_ids = _otel_trace_ids()

    def format(self, record: logging.LogRecord) -> str:
        line: dict[str, object] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": record.getMessage(),
        }
        line.update({k: v for k, v in vars(record).items() if k not in _STANDARD_ATTRS})
        ids = self._trace_ids()
        if ids:
            line["trace_id"], line["span_id"] = ids
        if record.exc_info and record.exc_info[0] is not None:
            line["exception"] = record.exc_info[0].__name__
        return json.dumps(line, default=str, separators=(",", ":"))


def configure_logging(level: LogLevel, stream: IO[str]) -> logging.Handler | None:
    """Send the library's logs to `stream` as JSON lines; return the handler to remove later."""
    logger = logging.getLogger(LOGGER_NAME)
    if level == "off":
        return None
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(level.upper())
    logger.propagate = False
    return handler


def remove_logging(handler: logging.Handler | None) -> None:
    if handler is not None:
        handler.flush()
        logging.getLogger(LOGGER_NAME).removeHandler(handler)


class LoggedProvider:
    """A `ChatProvider` decorator: one `provider.request` line per request, no content."""

    def __init__(self, inner: ChatProvider) -> None:
        self._inner = inner
        self._log = logging.getLogger(f"{LOGGER_NAME}.provider")

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def supports_logprobs(self) -> bool:
        return self._inner.supports_logprobs

    async def complete(self, request: CompletionRequest) -> Completion:
        started = time.monotonic()
        fields: dict[str, object] = {
            "gen_ai.provider.name": self._inner.name,
            "gen_ai.request.model": request.model,
        }
        try:
            completion = await self._inner.complete(request)
        except ProviderError as exc:
            fields["error.type"] = exc.kind.value
            fields["duration_ms"] = _ms_since(started)
            self._log.warning("provider.request", extra=fields)
            raise
        usage = completion.usage
        fields["duration_ms"] = _ms_since(started)
        fields["gen_ai.usage.input_tokens"] = usage.input_tokens
        fields["gen_ai.usage.output_tokens"] = usage.output_tokens
        fields["gen_ai.usage.cache_read.input_tokens"] = usage.cached_tokens
        self._log.info("provider.request", extra=fields)
        return completion


def _ms_since(started: float) -> float:
    return round((time.monotonic() - started) * 1000, 3)
