# 0002 First-token log-probabilities, sampling as the fallback

Status: accepted, 2026-12-01

## Context

A probability per option can come from token log-probabilities (one request, exact up to the
top-k cut-off) or from repeated sampling (N requests, noisy). Not every endpoint returns
log-probabilities, and chat APIs return at most 20 alternatives per position.

## Decision

- Answer keys are designed to be single tokens: `yes`/`no`, letters `A` to `T`, digits `0` to `9`.
  This caps `OneOf` at 20 options and `Scale` at single digits.
- Log-probability path: one request, `max_completion_tokens=1`, `temperature=0`, `top_logprobs=20`.
  Tokens are normalised (whitespace, case, punctuation) and summed per key, then renormalised over
  the valid keys. `coverage` reports the mass that landed on valid keys before renormalising.
- Sampling path: `samples` independent requests (default 20) at `temperature=1`, each with
  `seed + i` when a seed is given. Not the `n` parameter: the OpenAI SDK documents that newer
  models reject an explicit `n`. Each key gets a 95% Wilson score interval, which behaves at 0 and
  N where the normal approximation does not.
- `method="auto"` uses log-probabilities when the provider supports them and falls back to sampling
  when the response has none or no valid key appears in the top 20.

## Consequences

The sampling path costs about N times the tokens. Both paths are tested against scripted provider
responses, and the benchmark compares their calibration error and cost.
