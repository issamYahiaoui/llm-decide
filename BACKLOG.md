# Backlog

Ranked. One item per session, top first, delivered with tests and docs, then ticked.
New ideas go at the bottom. Items Issam has reordered stay where he put them.

- [x] **OpenTelemetry GenAI telemetry.** Reason: STANDARDS 4.7 gap recorded in ADR 0005.
  Check: with an OTLP exporter configured, `decide` emits one `chat {model}` span per request
  (GenAI semantic conventions v0.1.0, pinned in an ADR) and `calibrate` emits
  `gen_ai.evaluation.result` events with the git commit; with no exporter, a test proves nothing
  is emitted and no prompt text is recorded.
- [ ] **Anthropic adapter (sampling path).** Reason: the most common provider without
  log-probabilities, so the fallback gets a real native adapter. Check: integration test against
  scripted HTTP responses via the official SDK's custom HTTP client; `--provider anthropic` works
  in the CLI.
- [ ] **Real-model calibration in CI when a key is present.** Reason: the README's calibration
  number comes from scripted fixtures. Check: a CI job runs `calibrate --provider openai` only
  when `OPENAI_API_KEY` is set, uploads the report, and the README states model, date and ECE
  from that run, generated, not typed.
- [ ] **Temperature scaling.** Reason: a judge's raw probabilities are often overconfident; a fitted
  temperature fixes most of it. Check: `llm-decide calibrate --fit-temperature` fits on the fixture
  set, the report shows ECE before and after, and the fitted value is stored with the question
  set version.
- [ ] **Multi-token option scoring.** Reason: `OneOf` caps at 20 single-token keys. Check: for
  providers that return prompt log-probabilities (vLLM, llama.cpp), options can be scored by full
  label likelihood; tested against scripted responses.
- [ ] **pytest plugin for judges.** Reason: `agent-trajectory-evals` users want
  `assert_judged(trajectory, "task_completed", threshold=0.7)` with readable failure output.
  Check: plugin registered by entry point, tested with `pytester`.
- [ ] **Disk cache keyed by prompt, model and question fingerprint.** Reason: re-running a
  calibration or an eval should not pay twice. Check: a second identical run makes zero provider
  requests; changing the question set version misses the cache.
- [ ] **Batch progress and cost budget.** Reason: long batches need a progress callback and a hard
  token budget that stops new requests. Check: `decide_many(..., budget_tokens=N)` returns
  `DecisionFailure(kind=budget_exceeded)` for items not started once the budget is spent.
- [ ] **Agreement metrics between two judges.** Reason: before swapping a judge version, see how
  often old and new agree. Check: `llm-decide compare set@1.0.0 set@1.1.0 fixtures.jsonl` prints
  agreement and Cohen's kappa and writes them into the HTML report.
- [ ] **Publish to PyPI when the repository is public.** Reason: the publishing job exists but is
  disabled. Check: flip the `if: false` in `release.yml`, configure trusted publishing, and a
  release produces a wheel on PyPI.
- [ ] **Grafana dashboard and JSON logs.** Reason: STANDARDS 4.7 asks for a dashboard as code and
  structured logs carrying the trace id; ADR 0006 leaves both open. Check: `ops/grafana/` holds a
  dashboard (request latency, tokens, error rate by `error.type`, ECE over commits) provisioned into
  the `obs` compose profile, linked from the README, and a test proves each CLI log line is JSON with
  the active trace id.
- [ ] **Drop the OpenTelemetry version pins.** Reason: the `otel` extra holds
  `opentelemetry-util-genai<1.2` and adds `httpx` only for `opentelemetry-instrumentation-openai-v2`
  2.4b0. Check: with a newer instrumentation release both pins are removed and
  `tests/integration/test_otel.py` passes unchanged.
