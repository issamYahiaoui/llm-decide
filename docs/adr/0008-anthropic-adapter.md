# 0008 A native Anthropic adapter on the sampling path

Status: accepted, 2026-12-04

## Context

The Anthropic Messages API is a common provider that returns no token log-probabilities, so it can
only use the sampling path. Pointing the OpenAI-compatible adapter at a compatibility layer would
hide what the API actually does with each setting. The current API version (`2026-10-21`, the
default of `anthropic` 2.x) also changes what a request may carry: it rejects `temperature`,
`top_p` and `top_k`, has no `seed`, and current models think before answering, with thinking
counted against `max_tokens`.

## Decision

- `AnthropicMessagesProvider` wraps the official `anthropic` SDK (2.x, an optional extra) behind the
  same `ChatProvider` port. It reports `supports_logprobs = False`, so `method="auto"` samples.
- It sends `model`, `system`, the user message and `max_tokens`, and nothing else by default. It
  never sends `temperature` or `seed`: every sample is drawn at the model's default temperature,
  which matches the sampling path's default of 1.0, and sampled runs against this provider are not
  reproducible. The integration tests assert that none of these fields is sent.
- `max_tokens` is raised to `min_output_tokens` (default 1024). The sampling path asks for 3 tokens,
  which would leave a thinking model no room for the answer. Only `text` blocks are read; an answer
  cut off by the limit parses to no answer and counts against `coverage`.
- `effort` is optional and sent as `output_config.effort` only when set. `low` suits a one-word
  answer and costs less; leaving it unset keeps the model's own default and works on models that do
  not accept the field.
- A `refusal` stop reason is a failed sample (`provider_error`), not an answer. HTTP errors map to
  the same `FailureKind`s as the OpenAI adapter.
- Telemetry: the SDK emits its own GenAI `chat` span per request (`anthropic.messages.create`) from
  the request as sent. `Telemetry.instrument` routes it to the configured tracer provider instead of
  wrapping the adapter, so the span shows the real `max_tokens` and effort rather than the
  temperature and seed the use case asked for and the API never received.

## Consequences

`--provider anthropic` works in the CLI with `LLM_DECIDE_API_KEY` (or the SDK's own credential
lookup) and an optional `LLM_DECIDE_BASE_URL`. A decision costs `samples` requests, each with room
for thinking, so effort is the main cost lever. The SDK's span name differs from the `chat {model}`
name the other providers get, and the SDK emits no `gen_ai.client.*` metrics for these requests.
