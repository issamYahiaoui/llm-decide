# 0006 OpenTelemetry GenAI telemetry, pinned to semantic-conventions-genai v0.1.0

Status: accepted, 2026-12-02. Supersedes the telemetry part of ADR 0005.

## Context

The goal is OpenTelemetry with the GenAI semantic conventions, pinned to release v0.1.0
of `open-telemetry/semantic-conventions-genai` (still experimental), using what an SDK already emits
and never hand-writing a span an SDK can produce. Telemetry must be off by default, must not record
prompts or completions, and eval scores go out as `gen_ai.evaluation.result` events with the commit.

## Decision

- **Pinned conventions: semantic-conventions-genai v0.1.0.** Spans are `chat {gen_ai.request.model}`
  (kind `CLIENT`) with `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.*`,
  `gen_ai.usage.*` and, on failure, `error.type`.
- **The OpenAI adapter** is traced by the official `opentelemetry-instrumentation-openai-v2`
  (2.4b0), which emits those spans and the `gen_ai.client.*` metrics on the latest experimental
  conventions. We do not wrap it, so there is exactly one span per request.
- **The Anthropic adapter** is traced by the `anthropic` SDK's own spans, routed to the same tracer
  provider (ADR 0008).
- **Every other provider** (the fake, or a user's own `ChatProvider`) is wrapped in `TracedProvider`,
  a decorator over the port that drives the maintained `opentelemetry-util-genai` `TelemetryHandler`.
  The handler, not our code, builds the span, its attributes and the metrics. `error.type` is the
  `FailureKind` (`timeout`, `rate_limited`, ...), which is low-cardinality by construction.
- **Calibration runs** emit one `gen_ai.evaluation.result` log event per metric
  (`llm_decide.calibration.ece`, `.max_calibration_error`, `.brier`, `.accuracy`) with
  `gen_ai.evaluation.score.value`, `gen_ai.request.model`, the question set key and fingerprint, and
  `vcs.ref.head.revision` (from `LLM_DECIDE_COMMIT`, `GITHUB_SHA`, or `git rev-parse HEAD`).
- **Off unless configured.** The CLI builds the pipeline only when `OTEL_EXPORTER_OTLP_ENDPOINT` (or
  the traces-specific variable) is set, and only with the `otel` extra installed. It exports OTLP over
  HTTP and sets no global providers. Content capture stays at the libraries' default, off.
- **Version pins.** `opentelemetry-util-genai` is held below 1.2 because 1.2b0 removed a module that
  `opentelemetry-instrumentation-openai-v2` 2.4b0 imports; the extra also lists `httpx`, which the
  instrumentation imports without declaring. Both pins come off when the instrumentation catches up.

## Consequences

`docker compose --profile obs up` shows traces, token and duration metrics, and calibration quality
over time in the bundled Grafana (`grafana/otel-lgtm`). The adapter is optional: the core library still
has two runtime dependencies. Structured JSON logs and a dashboard in `ops/grafana/` are not built yet
and are on the backlog.
