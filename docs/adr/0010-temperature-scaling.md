# 0010 Temperature scaling, stored per question set version and model

Status: accepted, 2026-12-08

## Context

A judge's probabilities are often overconfident: it says 0.95 and is right 80% of the time. The
calibration report shows the gap but did nothing about it. Temperature scaling (Guo et al., 2017,
"On Calibration of Modern Neural Networks") fixes most of such a gap with one number and never
changes which answer wins, so accuracy and every existing decision stay the same.

## Decision

- `domain/temperature.py` treats each log-probability as a logit and divides it by `T`:
  `p_i ** (1/T)`, renormalised. Keys with probability 0 stay at 0. The module is pure Python with
  no I/O, so it runs everywhere the domain runs.
- `T` minimises the mean negative log-likelihood of the labels. That loss is convex in `1/T`, so a
  golden-section search over `1/T` in `[1/20, 1/0.05]` finds the minimum exactly, with no SciPy or
  NumPy dependency. The fit is deterministic.
- `llm-decide calibrate --fit-temperature` fits on the fixture set, scores the same items again
  with `T` applied, and shows ECE, MCE, Brier and log-likelihood before and after in the terminal
  and the HTML report. The report says the after column is in-sample.
- The value is stored in `questions/temperatures.json`, keyed by `name@version`, then by model,
  with the set's fingerprint, the method, the item count and the before and after scores. A
  temperature means nothing for other questions or another model; `lookup` refuses a missing entry
  or one whose fingerprint differs, the same way the question lock refuses drift.
- `llm-decide ask --calibrated` applies the stored value. It looks the value up before calling the
  provider, so a missing fit costs no request. Sampling intervals describe raw counts, so a
  rescaled sampling distribution drops them.
- `make calibrate` fits on every CI run so the report artifact and the site show the section; a
  test fails if the committed `questions/temperatures.json` no longer matches a fresh fit.

## Consequences

- One parameter can only fix a gap that is the same shape at every confidence. A judge that is
  overconfident at 0.9 and underconfident at 0.6 needs more (histogram binning, isotonic
  regression), which this does not do.
- Fitting and scoring on the same 40 items flatters the after column. On the scripted fixtures the
  fit lowers the log-likelihood but not the 10-bin ECE, which is noisy at that size; the report
  shows both rather than picking the better one. Fit on a held-out set for numbers you rely on.
- `ask --json` output does not record that a temperature was applied; callers that need that should
  keep the `--calibrated` flag with the result.
