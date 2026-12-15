# 0015 Agreement between two judge versions

Status: accepted, 2026-12-15

## Context

A question set version is the judge. Rewording a question or changing its options bumps the
version (ADR 0003), but nothing showed what the bump does to the answers. Before swapping
`reviews@1.0.0` for `reviews@1.1.0` in an eval, a user wants to know how often the two agree on
the same items, and whether the new one is better or only different.

## Decision

- `llm-decide compare A B fixtures.jsonl` takes each judge as a TOML path or as `name@version`,
  looked up recursively under `--sets-dir` (default `questions/`). Both are checked against the
  lock, like every other command. Older or candidate versions live as their own files, for
  example `questions/candidates/reviews-1.1.0.toml`.
- Both versions run through one `Decider` with the same provider, model and method, by reusing the
  calibration use case. The fixtures are the labelled JSONL that `calibrate` reads, so each judge's
  accuracy against the labels is reported beside the agreement.
- A judge's answer is its predicted key. Agreement is the share of items with the same key.
  Cohen's kappa corrects it for chance with each judge's own answer rates. It is computed per
  question and once over all questions, where an answer is qualified by its question so that two
  yes/no questions do not share categories. When both judges give one answer to every item,
  kappa is undefined and reported as `n/a` instead of a number.
- Only questions in both versions are compared; the others are listed as skipped. An item either
  judge failed on is left out of the agreement and its failure is kept in the run.
- The fake provider gets no fixture script in `compare`. The fixture answers are scripted per
  subject, so both versions would get the same answer and always agree. Unscripted, the fake
  answers from a hash of the whole prompt: an unchanged question agrees with itself and a
  reworded one gets its own answers. `--fake-script` still applies.
- The HTML report is rendered by the same module and tokens as the calibration report: tiles for
  agreement, kappa and chance agreement, a table per question, and every disagreement with both
  probabilities and the label.

## Consequences

- With the fake provider the numbers show the mechanics, not the quality of a real judge. Run it
  with `--provider openai` or `--provider anthropic` for a real answer.
- Agreement uses predicted keys only. Two judges that agree on the key but differ in confidence
  agree here; the calibration report of each version shows the confidence side.
- Kappa on a few dozen items has a wide interval; the report states the item count beside it.
