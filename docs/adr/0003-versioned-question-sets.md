# 0003 Versioned question sets with a fingerprint lock

Status: accepted, 2026-12-01

## Context

A judge's question is part of its definition. Rewording "Is the answer correct?" changes every
score produced after it, and old results become incomparable without anyone noticing.

## Decision

- Questions live in TOML question sets with a `name` and a semantic `version`.
- The fingerprint is `sha256` over the canonical JSON of the questions (sorted keys, no spaces).
- `questions/questions.lock.json` maps `name@version` to its fingerprint. `llm-decide lock` adds
  entries and refuses to overwrite a drifted one; `lock --check` and `load_verified` fail when a
  locked version's content changed. CI runs `lock --check` and a test checks every committed set.
- Every `Decision` carries `question_set`, `version` and `fingerprint` in its `ref`.

## Consequences

Changing a question means bumping the version and locking it, so history stays interpretable.
Old versions can be kept as separate files when results need to be re-run on them.
