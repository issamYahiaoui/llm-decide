# 0009 Real-model calibration in CI, recorded at release

Status: accepted, 2026-12-07

## Context

The calibration numbers in the README came only from scripted fixture distributions. They measure
the method, not a model, and a reader asking "how calibrated is a real judge?" had to run it
themselves. CI must still pass without API keys, and a number in the README must come from a
script, never be typed.

## Decision

- `make calibrate-real` runs `llm-decide calibrate --provider openai` on the same 40 labelled
  reviews, then `scripts/record_real_calibration.py` keeps the aggregate numbers (model, method,
  ECE, MCE, Brier, accuracy, requests, tokens, date, commit) in `bench/calibration-real.json`, and
  `scripts/numbers_table.py` renders them as a row of the README table. No review text, prompt or
  answer is kept.
- The `calibrate-real` CI job runs only when the `OPENAI_API_KEY` secret is set and is skipped with
  a notice otherwise, so forks and keyless clones stay green. It uploads the HTML report and the
  summary as the `calibration-real` artifact. The model is the `CALIBRATION_MODEL` repository
  variable, default `gpt-4.1-mini`, a model that returns log-probabilities.
- The release workflow downloads that artifact from the CI run it follows, and semantic-release
  commits the summary and the regenerated README in the release commit and attaches the report to
  the GitHub Release. A pull request never writes to `main`, and the numbers on `main` always come
  from a run on a commit that passed CI.
- A run with any failed item fails the job and records nothing: a partial run would understate the
  error on the hard items.
- Without a recorded run the row reads "not measured yet", also generated.

## Consequences

- With a key configured, every CI run spends about 40 small requests (one per review on the
  log-probability path, 20 per review when sampling).
- The README row changes only when a release happens, so it can lag the code by the commits since
  the last release.
- A provider outage turns the job red and blocks merging until it passes on a re-run.
