<p align="center">
  <img src="assets/banner-light.svg#gh-light-mode-only" alt="Verdict: ask a model a typed question and get probabilities, not prose." width="100%">
  <img src="assets/banner-dark.svg#gh-dark-mode-only" alt="Verdict: ask a model a typed question and get probabilities, not prose." width="100%">
</p>

**[Try it in your browser](https://llm-decide.mr-issam-yahiaoui.workers.dev/playground/)**: no install, no sign-up, no key.

# ⚖️ Verdict

Ask a model a typed question and get probabilities, not prose.

[![CI](https://github.com/issamYahiaoui/llm-decide/actions/workflows/ci.yml/badge.svg)](https://github.com/issamYahiaoui/llm-decide/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<p align="center">
  <img src="assets/demo.gif" alt="Terminal recording: llm-decide answers a yes/no question about a review with 96% no from log-probabilities, then a one-of question by sampling 20 times with 95% Wilson intervals, then prints a calibration summary." width="100%">
</p>

Still image: [`assets/demo.png`](assets/demo.png). Walkthrough video (under 3 minutes, captioned): [`docs/walkthrough.mp4`](docs/walkthrough.mp4).
Live site: <https://llm-decide.mr-issam-yahiaoui.workers.dev>, deployed by the release workflow to Cloudflare Workers with the demo, the video and the latest calibration report. The demo runs on the fake provider with scripted answers.

The [playground](https://llm-decide.mr-issam-yahiaoui.workers.dev/playground/) runs this library's own wheel in the browser under Pyodide. You edit what a provider would have returned (first-token log-probabilities, sampled answers, or both), the strategy and a confidence threshold, and see the decision, its confidence, the 95% intervals and whether it abstains. No model is called, so the presets are hand-written example responses, not a model's output. Nothing you type leaves the page. Details in [ADR 0007](docs/adr/0007-browser-playground.md).

## Quickstart

Install from PyPI with `pip install llm-decide` (or `uv add llm-decide`) once the first upload is
out; until then, `pip install "llm-decide @ git+https://github.com/issamYahiaoui/llm-decide"`.
From a clone:

```bash
uv sync
uv run llm-decide ask "Stopped working after three days." --yes-no "Is this review positive?"
uv run llm-decide calibrate fixtures/calibration.jsonl --set questions/reviews.toml --out report.html
```

That runs on the deterministic fake provider and needs no key. For a real model, point it at any
OpenAI-compatible endpoint (`LLM_DECIDE_PROVIDER=openai`, `LLM_DECIDE_BASE_URL`, `LLM_DECIDE_API_KEY`,
`LLM_DECIDE_MODEL`; see [`.env.example`](.env.example)) and install the extra: `pip install "llm-decide[openai]"`.
For the Anthropic Messages API, install `llm-decide[anthropic]` and pass `--provider anthropic`:

```bash
export LLM_DECIDE_API_KEY=...   # or ANTHROPIC_API_KEY
uv run llm-decide ask "Stopped working after three days." --yes-no "Is this review positive?" \
  --provider anthropic --model claude-opus-5-5 --samples 10
```

It returns no log-probabilities, so it always takes the sampling path (see
[ADR 0008](docs/adr/0008-anthropic-adapter.md) for what that means for temperature, seeds and
thinking).

From Python:

```python
from llm_decide import Decider, YesNo
from llm_decide.adapters.openai_chat import OpenAIChatProvider

decider = Decider(
    OpenAIChatProvider(base_url="https://api.openai.com/v1", api_key="..."), "gpt-4.1-mini"
)
outcome = await decider.decide(YesNo(id="positive", text="Is this review positive?"), review_text)
if outcome.ok:
    print(outcome.distribution.p("yes"), outcome.distribution.method)  # 0.93 logprobs
else:
    print(outcome.kind, outcome.message)  # e.g. FailureKind.TIMEOUT, never an exception
```

## The headline number

On the 40 labelled fixture reviews, reading the first token's log-probabilities gives an expected
calibration error less than half of 20-sample voting, with 1 request per decision instead of 20.
The fixture distributions are scripted, not a real model's, so this measures the method (the
sampling estimate adds noise on top of the same underlying distribution), not any model.
Reproduce with `make bench`; the numbers below are generated from `bench/results.json`.

The real-model row comes from `make calibrate-real`: CI runs the same fixtures against an
OpenAI-compatible model when the `OPENAI_API_KEY` secret is set, uploads the HTML report as the
`calibration-real` artifact, and each release records the model, date, commit and ECE from that run
in `bench/calibration-real.json`, which the table is generated from. The release notes carry the
report. The model is the `CALIBRATION_MODEL` repository variable (default `gpt-4.1-mini`); set
`CALIBRATION_SUPPORTS_LOGPROBS=false` for one without log-probabilities. Only aggregate numbers are
kept, never review text or answers.

## By the numbers

<!-- NUMBERS:START -->
| Metric | Value | How it was measured |
|---|---|---|
| Source code | 3078 lines of Python | `scc src`, code lines only |
| Test code | 2518 lines of Python | `scc tests`, code lines only |
| Tests | 201 tests, 96.7% line coverage, 10.47 s | `pytest --cov=llm_decide`, wall time of the whole suite |
| Runtime dependencies | 2 (pydantic>=2.11, pydantic-settings>=2.10) | `[project.dependencies]`; `openai` and `anthropic` are optional extras |
| Wheel size | 66.2 KB | `uv build --wheel` |
| Overhead per decision, log-probabilities | p50 0.345 ms, p95 0.674 ms | fake provider with a fixed 10 ms delay, delay subtracted; 50 runs after 5 warm-up; 4 CPU x86_64, Python 3.12.3, commit `461fb2b`, 2026-12-01 |
| Overhead per decision, sampling (n=20) | p50 1.651 ms, p95 1.881 ms | same setup, 20 concurrent samples; 50 runs after 5 warm-up |
| Cost per decision | log-probabilities: 1 request, 70 in / 1 out tokens; sampling: 20 requests, 1400 in / 20 out tokens | fake provider usage (tokens estimated as characters / 4) for one review question |
| Calibration error (ECE) | log-probabilities 0.0593, sampling n=20 0.1394 | 40 labelled reviews with scripted (not real) model distributions; sampling is the mean over 10 seeds |
| Calibration error (ECE), real model | not measured yet | CI runs `make calibrate-real` when the `OPENAI_API_KEY` secret is set |
<!-- NUMBERS:END -->

`make stats` and `make bench` regenerate this table; CI fails if it is out of date.

## How it works

```mermaid
flowchart LR
  Q[Typed question<br/>yes_no / one_of / scale] --> R[Render prompt<br/>answer keys: yes,no / A,B,C / 1..5]
  R --> P{Provider returns<br/>log-probabilities?}
  P -- yes --> L[1 request, max 1 token,<br/>top-20 alternatives]
  L --> N[Sum probability per key,<br/>renormalise, report coverage]
  P -- no --> S[N independent samples,<br/>concurrent, seeded]
  L -. no valid key in top 20 .-> S
  S --> W[Count answers,<br/>95% Wilson interval per key]
  N --> D[Decision<br/>probabilities, method, usage,<br/>question set version + hash]
  W --> D
  P -. timeout, 429, bad output .-> F[DecisionFailure<br/>typed kind, never raised]
```

- **Question types.** `YesNo`, `OneOf` (up to 100 options, keyed A, B, C..., so every answer is one
  token up to Z) and `Scale` (single digits, 0 to 9). Each is a Pydantic model, so question sets
  load from TOML. The first-token path covers up to 20 options; past that, `auto` samples.
- **Log-probability path.** One request with `max_completion_tokens=1`, `temperature=0` and
  `top_logprobs=20`. Alternatives such as `Yes`, ` yes` and `YES` are merged into the key `yes`.
  `coverage` reports how much of the probability mass landed on valid keys before renormalising.
- **Sampling fallback.** When the endpoint has no log-probabilities, or none of the top 20 tokens
  is a valid key, it sends `samples` independent requests (default 20) instead of `n`, which newer
  models reject. Each answer key gets a 95% Wilson score interval.
- **Label likelihood (vLLM).** `--method likelihood` scores each option by its full label instead
  of a one-letter key, so `billing dispute` and `billing question` are compared as whole phrases.
  One `/v1/completions` request sends the question followed by each label with `echo`,
  `max_tokens=0` and `logprobs=1`; the server returns the log-probability of every prompt token and
  generates nothing. The label's tokens are summed and a softmax over the options gives the
  distribution; `coverage` is the mass the model put on the full labels. vLLM's OpenAI-compatible
  server supports this; llama.cpp's server rejects `echo`, so it does not. From Python:

  ```python
  from llm_decide.adapters.openai_completions import OpenAICompletionsScorer

  scorer = OpenAICompletionsScorer(base_url="http://localhost:8000/v1", api_key="local")
  decider = Decider(chat_provider, "Qwen/Qwen3-8B", scorer=scorer)  # auto now uses likelihood
  ```
- **Never raises.** `decide` returns `Decision` or `DecisionFailure` with a `FailureKind`
  (`timeout`, `rate_limited`, `provider_error`, `connection_error`, `no_valid_answer`,
  `invalid_request`, `budget_exceeded`, `unexpected`). Calls run concurrently under one
  semaphore per event loop.
- **Versioned question sets.** A set has a name, a version and a SHA-256 fingerprint of its
  questions. `questions/questions.lock.json` records the fingerprint of every released version;
  editing a question without bumping the version is refused by `llm-decide lock --check`, by
  `load_verified`, and in CI. Every `Decision` carries set, version and fingerprint.
- **Calibration report.** `llm-decide calibrate` runs a labelled JSONL fixture set and writes a
  self-contained HTML report with a reliability curve, ECE, MCE and Brier score. CI uploads it as
  an artifact on every run, and a real-model report as well when a key is configured.
- **Temperature scaling.** `llm-decide calibrate --fit-temperature` fits one temperature that
  softens an overconfident judge (or sharpens an underconfident one), shows ECE, MCE, Brier and
  log-likelihood before and after, and stores the value in `questions/temperatures.json` under the
  question set version and model. `llm-decide ask --calibrated` applies it. The predicted answer
  never changes, only how sure it is. From Python: `scale_distribution(decision.distribution, t)`.
- **Agreement between two judges.** Before swapping a question set version, run both on the same
  labelled fixtures. `llm-decide compare` prints agreement and Cohen's kappa per question and over
  all questions, each version's accuracy, and every item they answered differently; `--out`
  writes the same as an HTML report. A set is a TOML path or a `name@version` found under
  `questions/`:

  ```bash
  llm-decide compare reviews@1.0.0 reviews@1.1.0 fixtures/calibration.jsonl --out build/compare.html
  ```

  With the default fake provider the answers come from a hash of each prompt, so the numbers show
  how the command works; add `--provider openai` or `--provider anthropic` to compare real judges.
- **Judge for [`agent-trajectory-evals`](https://github.com/issamYahiaoui/agent-trajectory-evals).**
  `TrajectoryJudge` validates a C1 trajectory, renders it, and asks a yes/no question from a
  versioned set: `judge.judge_sync(trajectory).passed`.
- **pytest plugin.** Installing the package registers an `assert_judged` fixture. Point it at a
  question set in your pytest configuration and call it like an assertion:

  ```toml
  # pyproject.toml
  [tool.pytest.ini_options]
  llm_decide_question_set = "questions/trajectory.toml"
  llm_decide_lock = "questions/questions.lock.json"  # optional: refuse a drifted set
  ```

  ```python
  def test_agent_finishes(assert_judged, trajectory):
      assert_judged(trajectory, "task_completed", threshold=0.7)
  ```

  A failure shows what the judge saw and how sure it was:

  ```text
  E   llm_decide.pytest_plugin.JudgeAssertionError: judge said no: trajectory@1.0.0 task_completed
  E     question:     Did the agent complete the task, with a final answer supported by its tool results?
  E     P(yes):       0.300, needs >= 0.700
  E     method:       sampling over 20 samples, 95% CI 0.145 to 0.519, model fake-1
  E     trajectory:   run run-0001, task capital-of-australia, 2 steps, stopped: completed
  E     tool errors:  1
  E     final answer: Sydney
  ```

  The provider and model come from the same `LLM_DECIDE_*` variables as the CLI (the fake by
  default, so a suite runs without keys). A judge that cannot decide (timeout, rate limit) fails
  the test rather than passing it. Every verdict is stored as a test property, so it lands in
  `--junitxml` reports, and the terminal report ends with a count of judgements (`-v` lists each
  one). It works in async tests too. To use your own provider, override the
  `llm_decide_decider` fixture in a `conftest.py`; `llm_decide_question_set` can be overridden the
  same way, and `--llm-decide-question-set PATH` sets the file for one run.

- **Disk cache (optional).** `--cache DIR` (or `LLM_DECIDE_CACHE_DIR`) stores each successful
  decision as a JSON file, so re-running a calibration or an eval pays nothing for what it already
  asked. The key covers the provider, model, rendered prompt, question, question set version and
  fingerprint, and the decision options, so a new model, an edited subject or a bumped question set
  version misses the cache instead of reusing an old answer. A cached result reports zero requests
  and says "from cache"; failures are never stored. `--no-cache` ignores the variable for one run.
  From Python: `Decider(provider, model, cache=DiskCache(Path(".llm-decide-cache")))`.

  ```bash
  llm-decide calibrate fixtures/calibration.jsonl --set questions/reviews.toml --cache .llm-decide-cache
  # the same command again makes 0 provider requests
  ```

- **Token budget and progress for batches.** `decide_many(requests, budget_tokens=N)` stops
  sending new requests once finished decisions have spent N input plus output tokens. Every item
  not started by then comes back as `DecisionFailure(kind=budget_exceeded)` with zero usage, unless
  the cache answers it for free, so a capped run with `--cache` picks up where the last one
  stopped. Decisions already running finish, so the total can pass N by what at most `concurrency`
  decisions spend; lower `concurrency` for a tighter cap. `on_progress=callback` receives a
  `BatchProgress` (done, total, failed, cached, tokens) after each decision.

  ```bash
  llm-decide calibrate fixtures/calibration.jsonl --set questions/reviews.toml \
    --budget-tokens 20000 --progress   # one "decided 12/40 · 0 failed · ..." line per item on stderr
  ```

- **Telemetry (optional).** With `pip install "llm-decide[otel]"` and `OTEL_EXPORTER_OTLP_ENDPOINT`
  set, every provider request is a `chat {model}` span with token usage and `error.type`, plus
  `gen_ai.client.*` duration and token metrics (OpenTelemetry GenAI conventions v0.1.0), and
  `calibrate` sends ECE, MCE, Brier and accuracy as `gen_ai.evaluation.result` events tagged with the
  git commit. Each CLI run is one trace: an `llm-decide {command}` span with the request spans
  under it. Without the endpoint nothing is configured or sent. From Python:
  `telemetry = Telemetry.from_env()`, then `Decider(telemetry.instrument(provider), model)`.

- **Grafana dashboard.** `docker compose --profile obs up` runs a calibration against a local
  Grafana at `http://localhost:3000` whose home page is the
  [Verdict dashboard](ops/grafana/dashboards/llm-decide.json): request latency (p50, p95),
  requests by model, tokens by type, error rate by `error.type`, calibration ECE by commit, and
  the recent run traces. The dashboard is code in `ops/grafana/`; a test checks that every metric
  and attribute it queries is one the library emits.

- **JSON logs.** `--log-level info` (or `LLM_DECIDE_LOG_LEVEL=info`) writes one JSON object per
  line to stderr: `run.start`, one `provider.request` per request (model, tokens, duration,
  `error.type`), `calibration.result` and `run.end`. With telemetry on, every line carries the
  run's `trace_id` and `span_id`, so a log line opens its trace. Off by default; no prompt,
  subject or completion text is ever logged.

  ```bash
  llm-decide ask "Sturdy, quiet, and easy to clean." --set questions/reviews.toml \
    --question positive --log-level info 2>&1 >/dev/null
  ```

  ```json
  {"time":"2026-12-17T09:28:30.288+00:00","level":"info","logger":"llm_decide.provider","event":"provider.request","gen_ai.provider.name":"fake","gen_ai.request.model":"fake-1","duration_ms":0.085,"gen_ai.usage.input_tokens":69,"gen_ai.usage.output_tokens":1,"gen_ai.usage.cache_read.input_tokens":0}
  ```

Code layout follows ports and adapters: `domain/` (questions, distributions, calibration, no I/O),
`application/` (the `ChatProvider`, `LabelScorer` and `DecisionCache` ports and the decide and calibrate use cases),
`adapters/` (fake, OpenAI-compatible chat and completions, files, disk cache, HTML report, trajectory judge, OpenTelemetry, JSON logs), and two thin transports, `cli.py` (arguments in `cli_args.py`) and `pytest_plugin.py`, which share
provider wiring in `wiring.py`.

## Design decisions and tradeoffs

- **First token by default** ([ADR 0002](docs/adr/0002-first-token-logprobs-and-sampling-fallback.md)).
  Answer keys are designed to be one token, so one position carries the whole answer. Full labels
  need a scored continuation per option, which only completion endpoints that echo prompt
  log-probabilities offer, so label likelihood is an optional second port
  ([ADR 0011](docs/adr/0011-label-likelihood.md)).
- **Sampling is a fallback, not a peer.** It costs N times the requests and adds sampling noise;
  its intervals make that noise visible rather than hiding it.
- **Fingerprint lock instead of trusting version strings**
  ([ADR 0003](docs/adr/0003-versioned-question-sets.md)). Versions are cheap to forget to bump;
  a hash is not.
- **An undecided judge fails the test** ([ADR 0012](docs/adr/0012-pytest-plugin.md)).
  `assert_judged` treats a timeout or rate limit like a low score: passing on an unknown score
  would let a flaky provider hide a broken agent.
- **Cache whole decisions, not provider calls** ([ADR 0013](docs/adr/0013-decision-cache.md)).
  Twenty unseeded samples share one request, so a request-level cache would replay one answer
  twenty times. A decision is keyed by everything that shapes it, including the question set
  version and fingerprint, and only successes are stored.
- **Compare judges on predicted answers, corrected for chance**
  ([ADR 0015](docs/adr/0015-judge-agreement.md)). Two judges that both say "yes" to 90% of items
  agree on most of them by chance alone; Cohen's kappa shows how much of the agreement is left
  after that, and is reported as `n/a` when it is undefined.
- **Published with trusted publishing** ([ADR 0016](docs/adr/0016-pypi-trusted-publishing.md)).
  A release uploads to PyPI through OIDC, with no stored token, and only from a job that runs no
  project code. CI checks the wheel and the PyPI page on every pull request.
- **Failures are values** ([ADR 0004](docs/adr/0004-typed-failures-and-concurrency.md)). A batch of
  500 judgements should not die on one 429.
- **One adapter, many endpoints.** The OpenAI-compatible adapter takes a base URL and key (C4), so
  vLLM, llama.cpp server, LiteLLM, OpenRouter or `llm-replay-proxy` work by configuration.
- **A native adapter where the API differs** ([ADR 0008](docs/adr/0008-anthropic-adapter.md)). The
  Anthropic adapter uses the official SDK and sends only what the API accepts: no temperature, no
  seed, and room for thinking before the answer.
- **Telemetry through maintained instrumentation only** ([ADR 0006](docs/adr/0006-opentelemetry-genai.md)).
  The OpenAI adapter is traced by `opentelemetry-instrumentation-openai-v2`, the Anthropic adapter
  by the `anthropic` SDK's own spans; other providers go
  through the `opentelemetry-util-genai` handler. Off unless an OTLP endpoint is set; prompts are
  never recorded.
- **A dashboard for short-lived runs** ([ADR 0017](docs/adr/0017-grafana-dashboard-and-json-logs.md)).
  A CLI run exports its metrics once, when it exits, so the panels read each run's final value
  instead of `rate()`. Logs are JSON on stderr, joined to traces by id rather than shipped over
  OTLP.
- **Real-model numbers only from CI** ([ADR 0009](docs/adr/0009-real-model-calibration-in-ci.md)).
  The real-model calibration row is written by a release from a CI run on a commit that passed,
  never by hand, and a run with any failed item records nothing.

- **One temperature, keyed by set version and model**
  ([ADR 0010](docs/adr/0010-temperature-scaling.md)). One parameter cannot overfit 40 items the
  way binning would, and it never flips an answer. A value fitted on other questions or another
  model is refused, not silently reused. The report's after column is in-sample.

## Comparison with existing tools

| Tool | What it does | Difference |
|---|---|---|
| [jev](https://github.com/feder-cr/jev) | A small local model behind a self-hosted "decision server" that returns P(yes) for a text and a question. | The closest idea. Verdict is a library you install, works with any OpenAI-compatible model, adds one-of and scale questions, a sampling fallback, versioned question sets and calibration reports. jev needs no API at all. |
| [OpenAI cookbook: using logprobs](https://developers.openai.com/cookbook/examples/using_logprobs) | Recipe for classification confidence from `logprobs`. | A recipe, not a library: no token merging, no fallback, no failure typing. |
| [DeepEval G-Eval](https://github.com/confident-ai/deepeval) | LLM-as-judge metrics, with log-probability-weighted scores. | A full eval framework; Verdict is the small decision primitive underneath, with calibration reports for the judge itself. |
| [Outlines](https://github.com/dottxt-ai/outlines), [Instructor](https://github.com/567-labs/instructor) | Constrain or validate output into a type. | You get a typed answer, not a probability per answer. |

## When not to use this

- Open-ended answers, explanations or extraction: use structured outputs instead.
- Many options or long labels on a hosted chat API: without prompt log-probabilities they can only
  be sampled. Label likelihood needs a server such as vLLM.
- Reasoning models that hide or do not return log-probabilities and are expensive to sample 20 times.
- When you need the model to think before answering: a 1-token answer leaves no room for it.
- As ground truth. A well-calibrated 0.9 is still wrong one time in ten; read the report.

> [!NOTE]
> 40 labelled reviews is a small set: the real-model row shows how one model behaves on these
> reviews, not on your task. Run `llm-decide calibrate --provider openai` on your own labelled set
> to judge a model for your use.

## Contributing

Bug reports and ideas are welcome in [issues](https://github.com/issamYahiaoui/llm-decide/issues). Changes per release are in [`CHANGELOG.md`](CHANGELOG.md).

## License

[MIT](LICENSE)

<!-- SERIES:START -->
## Part of a series

Small, measured pieces of the agent stack. Each works alone and plugs into the next.

| | Repo | What it is |
|---|---|---|
| 📼 Tape | [`llm-replay-proxy`](https://github.com/issamYahiaoui/llm-replay-proxy) | Record real LLM API traffic once, replay it byte for byte in tests, in any language. |
| 🧰 Once | [`tool-once`](https://github.com/issamYahiaoui/tool-once) | Define an agent tool once in TypeScript; use it in every SDK and over MCP. |
| 🤺 Shootout | [`agent-harness-shootout`](https://github.com/issamYahiaoui/agent-harness-shootout) | The same ten agent tasks run through five harnesses, with trajectories, tokens, latency and success side by side. |
| 👣 Trail | [`agent-trajectory-evals`](https://github.com/issamYahiaoui/agent-trajectory-evals) | pytest assertions for what an agent did, not just what it said, with the score change posted on every pull request. |
| 📒 Ledger | [`agent-memory-ledger`](https://github.com/issamYahiaoui/agent-memory-ledger) | A memory service for agents where every write records why it happened and every recall shows its score. |
| 🎧 Callsift | [`callsift`](https://github.com/issamYahiaoui/callsift) | Classify call recordings into a strict QA schema using several engines fused by deterministic rules, with reproducible evals. |
| 🚧 Gatekeeper | [`rag-pr-gate`](https://github.com/issamYahiaoui/rag-pr-gate) | A RAG service where no retrieval change merges without its effect on recall and citation correctness showing up on the pull request. |
| ✍️ Countersign | [`agent-tool-confirm`](https://github.com/issamYahiaoui/agent-tool-confirm) | Human approval for destructive agent tool calls, as a small library: the model cannot change the arguments between preview and execution. |
| ⏱️ Stopwatch | [`voice-latency-bench`](https://github.com/issamYahiaoui/voice-latency-bench) | How much latency does your voice agent framework add, and how do Arabic and English compare? |
| 📞 Caller | [`voice-agent-evals`](https://github.com/issamYahiaoui/voice-agent-evals) | Regression tests for voice agents with pre-recorded callers, so the same call is placed the same way every time. |
| 🔦 Beacon | [`agent-observability-grafana`](https://github.com/issamYahiaoui/agent-observability-grafana) | One Grafana stack for agents built on any SDK: collector rules that normalise each SDK's telemetry to the OpenTelemetry GenAI conventions, and dashboards built only on those names. |
| ✂️ Tailor | [`llm-context-fit`](https://github.com/issamYahiaoui/llm-context-fit) | Fit a conversation into a token budget without breaking it: tool results are cut by whole records, stay valid JSON, and say how much was removed. |
| 🧹 Thrift | [`prompt-cache-lint`](https://github.com/issamYahiaoui/prompt-cache-lint) | Find what breaks your prompt cache, offline, in CI, and put a price on it. |
| **⚖️ Verdict** | [`llm-decide`](https://github.com/issamYahiaoui/llm-decide) | Ask a model a typed question and get probabilities, not prose. |
| 🚪 Open Door | [`ai-crawl-readiness`](https://github.com/issamYahiaoui/ai-crawl-readiness) | Can AI crawlers and answer engines actually read your site? One binary, one score, with evidence. |
| 🧱 Stack | [`agent-stack`](https://github.com/issamYahiaoui/agent-stack) | The whole series running together from one compose file. |
<!-- SERIES:END -->
