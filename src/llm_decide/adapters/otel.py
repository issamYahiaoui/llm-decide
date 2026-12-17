"""OpenTelemetry adapter: GenAI spans, metrics and evaluation events over OTLP.

Pinned to GenAI semantic conventions v0.1.0 (`open-telemetry/semantic-conventions-genai`, ADR 0006).
Installed with the `otel` extra: `pip install "llm-decide[otel]"`.

No request span is hand-written here:
- the OpenAI adapter is traced by the official `opentelemetry-instrumentation-openai-v2`;
- the Anthropic adapter is traced by the `anthropic` SDK itself, which emits one GenAI `chat` span
  per request (named `anthropic.messages.create`) with the request as actually sent;
- any other provider (the fake, or your own `ChatProvider`) is wrapped in `TracedProvider`, which
  drives the maintained `opentelemetry-util-genai` handler that emits `chat {model}` spans and the
  `gen_ai.client.*` metrics.

The one span this module starts itself is the `llm-decide {command}` run span around a CLI run,
which no SDK can produce; the request spans above become its children.

Prompts and completions are never recorded: content capture stays at the libraries' default (off)
unless the caller opts in with `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT`.
"""

from __future__ import annotations

import os
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field

from opentelemetry._logs import get_logger
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

# The two contrib packages below ship no py.typed marker; their inline annotations are complete.
from opentelemetry.instrumentation.openai_v2 import (  # pyright: ignore[reportMissingTypeStubs]
    OpenAIInstrumentor,
)
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import BatchLogRecordProcessor, LogRecordExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricReader, PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.trace import Span, StatusCode
from opentelemetry.util.genai.handler import (  # pyright: ignore[reportMissingTypeStubs]
    TelemetryHandler,
)

from llm_decide.application.calibrate import CalibrationRun
from llm_decide.application.ports import ChatProvider, Completion, CompletionRequest, ProviderError
from llm_decide.config import OTLP_ENDPOINT_VARS

SEMCONV_GENAI_VERSION = "0.1.0"
SCOPE = "llm_decide"
EVALUATION_EVENT = "gen_ai.evaluation.result"


def _error_type(exc: BaseException) -> str | None:
    """`error.type` is the typed failure kind (`timeout`, `rate_limited`, ...), low-cardinality."""
    return exc.kind.value if isinstance(exc, ProviderError) else None


class TracedProvider:
    """A `ChatProvider` decorator: one `chat {model}` span per provider request."""

    def __init__(self, inner: ChatProvider, handler: TelemetryHandler) -> None:
        self._inner = inner
        self._handler = handler

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def supports_logprobs(self) -> bool:
        return self._inner.supports_logprobs

    async def complete(self, request: CompletionRequest) -> Completion:
        call = self._handler.inference(
            self._inner.name, request_model=request.model, error_type_resolver=_error_type
        )
        with call:  # ends the span; a raised ProviderError marks it failed with `error.type`
            call.temperature = request.temperature
            call.max_tokens = request.max_tokens
            call.seed = request.seed
            completion = await self._inner.complete(request)
            call.input_tokens = completion.usage.input_tokens
            call.output_tokens = completion.usage.output_tokens
            call.cache_read_input_tokens = completion.usage.cached_tokens or None
        return completion


@dataclass
class Telemetry:
    """Configured OpenTelemetry pipeline. Build it with `Telemetry.from_env` or directly."""

    tracer_provider: TracerProvider
    logger_provider: LoggerProvider
    meter_provider: MeterProvider
    _instrumented_openai: bool = field(default=False, init=False)

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        span_exporter: SpanExporter | None = None,
        log_exporter: LogRecordExporter | None = None,
        metric_reader: MetricReader | None = None,
    ) -> Telemetry | None:
        """OTLP over HTTP when an OTLP endpoint is configured; None (telemetry off) otherwise.

        The exporters default to OTLP and read the standard `OTEL_EXPORTER_OTLP_*` variables;
        tests pass in-memory ones.
        """
        env = os.environ if env is None else env
        if not any(env.get(var) for var in OTLP_ENDPOINT_VARS):
            return None
        resource = Resource.create({"service.name": env.get("OTEL_SERVICE_NAME", "llm-decide")})
        tracer_provider = TracerProvider(resource=resource)
        tracer_provider.add_span_processor(BatchSpanProcessor(span_exporter or OTLPSpanExporter()))
        logger_provider = LoggerProvider(resource=resource)
        logger_provider.add_log_record_processor(
            BatchLogRecordProcessor(log_exporter or OTLPLogExporter())
        )
        reader = metric_reader or PeriodicExportingMetricReader(OTLPMetricExporter())
        meter_provider = MeterProvider(resource=resource, metric_readers=[reader])
        return cls(tracer_provider, logger_provider, meter_provider)

    def instrument(self, provider: ChatProvider) -> ChatProvider:
        """Trace every request `provider` makes, through SDK instrumentation where one exists."""
        if provider.name == "openai":  # the OpenAI SDK has official instrumentation; use it
            if not self._instrumented_openai:
                OpenAIInstrumentor().instrument(
                    tracer_provider=self.tracer_provider,
                    logger_provider=self.logger_provider,
                    meter_provider=self.meter_provider,
                )
                self._instrumented_openai = True
            return provider
        if provider.name == "anthropic":  # the Anthropic SDK emits its own spans; route them here
            from llm_decide.adapters.anthropic_messages import AnthropicMessagesProvider

            if isinstance(provider, AnthropicMessagesProvider):
                return provider.with_tracer_provider(self.tracer_provider)
        handler = TelemetryHandler(
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
            logger_provider=self.logger_provider,
        )
        return TracedProvider(provider, handler)

    @contextmanager
    def run_span(self, command: str) -> Generator[Span]:
        """One `llm-decide {command}` span around a CLI run: its requests become child spans and
        its log lines carry its trace id, so a run is one trace from end to end."""
        tracer = self.tracer_provider.get_tracer(SCOPE)
        with tracer.start_as_current_span(
            f"llm-decide {command}", attributes={"llm_decide.command": command}
        ) as span:
            yield span

    @staticmethod
    def record_exit(span: Span, code: int) -> None:
        """Exit code 0 is a success; anything else marks the run span as an error."""
        span.set_attribute("process.exit.code", code)
        if code != 0:
            span.set_status(StatusCode.ERROR)

    def record_calibration(self, run: CalibrationRun, commit: str | None) -> None:
        """One `gen_ai.evaluation.result` event per calibration metric, tagged with the commit."""
        logger = get_logger(SCOPE, logger_provider=self.logger_provider)
        common: dict[str, str | int] = {
            "gen_ai.request.model": run.model,
            "llm_decide.question_set": run.question_set,
            "llm_decide.question_set.fingerprint": run.fingerprint,
            "llm_decide.method": run.method,
            "llm_decide.items": run.summary.items,
            "llm_decide.failures": len(run.failures),
        }
        if commit:
            common["vcs.ref.head.revision"] = commit
        s = run.summary
        for name, value in (
            ("ece", s.ece),
            ("max_calibration_error", s.max_calibration_error),
            ("brier", s.brier),
            ("accuracy", s.accuracy),
        ):
            logger.emit(
                event_name=EVALUATION_EVENT,
                attributes={
                    **common,
                    "gen_ai.evaluation.name": f"llm_decide.calibration.{name}",
                    "gen_ai.evaluation.score.value": value,
                },
            )

    def shutdown(self) -> None:
        """Flush and stop every exporter; undo the OpenAI instrumentation."""
        if self._instrumented_openai:
            OpenAIInstrumentor().uninstrument()
            self._instrumented_openai = False
        self.tracer_provider.shutdown()
        self.logger_provider.shutdown()
        self.meter_provider.shutdown()
