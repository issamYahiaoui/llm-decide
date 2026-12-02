# 0005 Generated numbers; telemetry deferred

Status: accepted, 2026-12-01. The telemetry decision is superseded by ADR 0006.

## Context

STANDARDS 4.13 requires every number in the README to be generated and reproducible. STANDARDS 4.7
asks for OpenTelemetry GenAI conventions pinned to `open-telemetry/semantic-conventions-genai`
v0.1.0.

## Decision

- `scripts/stats.py` measures size (`scc`), tests (count, line coverage, wall time), runtime
  dependencies and wheel size into `bench/stats.json`.
- `bench/run.py` measures library overhead per decision on both paths with a fake provider that
  sleeps a fixed 10 ms (subtracted), with 5 warm-up and 50 measured runs on `time.perf_counter_ns`,
  reporting p50 and p95, plus usage per decision and ECE per path. Raw timings are committed in
  `bench/results.json`.
- `scripts/numbers_table.py` renders the README table from the two JSON files. CI fails when the
  README differs from the rendering, or when a fresh stats run disagrees on lines of code, test
  count or dependencies. Timings are machine-specific, so CI does not compare them.
- Telemetry: v1 ships without spans. When added, the decide use case will emit `chat {model}`
  spans only where no SDK instrumentation does, and calibration runs will emit
  `gen_ai.evaluation.result` events, pinned to semantic-conventions-genai v0.1.0. Telemetry stays
  off unless an exporter is configured. This is the first backlog item.

## Consequences

The README's numbers cannot drift silently. The library has no observability hooks in v1; this is
recorded as a known gap.
