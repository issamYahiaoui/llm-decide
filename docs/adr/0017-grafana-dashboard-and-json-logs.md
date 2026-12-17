# 0017 A Grafana dashboard for short-lived runs, and JSON logs joined to traces

Status: accepted, 2026-12-17. Completes the open points of ADR 0006.

## Context

ADR 0006 sends traces, GenAI metrics and evaluation events over OTLP, but left two things open:
a dashboard kept as code, and structured logs that carry the trace id. Verdict is mostly used
as a command that runs for seconds and exits, which shapes both.

## Decision

- **One trace per run.** With telemetry on, the CLI runs each command inside an
  `llm-decide {command}` span, with `process.exit.code` and an error status on a non-zero exit.
  No SDK produces such a span, so this is the only one we start ourselves; the request spans the
  SDKs and `opentelemetry-util-genai` emit become its children.
- **JSON lines on stderr.** `--log-level` or `LLM_DECIDE_LOG_LEVEL` turns on a stdlib `logging`
  handler that writes one JSON object per line with `time`, `level`, `logger`, `event`, the
  event's fields (named after the GenAI attributes where one exists), and the current `trace_id`
  and `span_id` when a span is active. stdout stays the command's own output. Off by default,
  like telemetry. A `LoggedProvider` decorator writes `provider.request` around the instrumented
  provider, so it never hides the provider's type from the SDK instrumentations.
- **No content in logs.** Lines hold names, counts, timings and failure kinds. Prompts, subjects
  and completions are never logged; a test checks it on the calibration fixtures.
- **Logs are not shipped over OTLP.** The SDK's `LoggingHandler` is deprecated in favour of a
  separate instrumentation package. Joining by trace id needs only the id in the line, and a
  container's stderr already goes to whatever log collector runs it.
- **Dashboard as code.** `ops/grafana/dashboards/llm-decide.json` is mounted into
  `grafana/otel-lgtm` by the `obs` compose profile and set as Grafana's home page. Panels: request
  latency p50 and p95, requests by model, tokens by type, error rate by `error.type`, ECE by commit
  from the `gen_ai.evaluation.result` events in Loki, and the recent run traces from Tempo.
- **Final values, not rates.** A run exports its metrics once, at exit, under its own
  `service.instance.id`. `rate()` needs two samples of one series and would show nothing, so the
  panels take each run's final value with `max_over_time` over the panel interval and add runs up.
- **Checked against the code.** A test runs a calibration through the real telemetry pipeline
  into in-memory exporters, translates the names the way Prometheus and Loki store OTLP data, and
  fails if the dashboard queries a metric, label or attribute that is not emitted.

## Consequences

- A run longer than the export interval (60 s) exports more than once and can be counted in two
  panel intervals. Batches that long are rare for a CLI; a long-lived service using the library
  should graph with `rate()` instead.
- The dashboard is checked by name, not rendered, in CI. A Grafana or Prometheus upgrade that
  changes how OTLP names are translated shows up as empty panels, not as a failing test.
