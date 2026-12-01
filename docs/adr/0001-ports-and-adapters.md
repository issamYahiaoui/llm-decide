# 0001 Ports and adapters, with Pydantic models in the domain

Status: accepted, 2026-12-01

## Context

Every model call must go through a port with a deterministic fake (STANDARDS 4.6), and the
library has to work with any OpenAI-compatible endpoint. Questions, question sets and
fixtures are loaded from files, so they are validated at a boundary.

## Decision

- `domain/`: questions, prompt rendering, distributions, calibration, question sets. No I/O.
- `application/`: the `ChatProvider` port (a `Protocol`), and the `decide` and `calibrate` use cases.
- `adapters/`: `FakeProvider`, `OpenAIChatProvider`, files (TOML, JSON, JSONL), HTML report,
  trajectory judge. The OpenAI SDK is imported only here, as an optional extra.
- `cli.py`: argument parsing, wiring, output.

Domain objects are frozen Pydantic v2 models rather than dataclasses. Pydantic is a validation
library, not a framework or I/O, and using it in the domain means a question set read from TOML
is the same object the domain computes a fingerprint over, with no mapping layer.

Patterns used: **adapter** for providers, **strategy** for the decision method (log-probabilities
or sampling, chosen per call by `DecideOptions.method`).

## Consequences

The core package depends on `pydantic` and `pydantic-settings` only. A new provider is one class
with `name`, `supports_logprobs` and `complete`.
