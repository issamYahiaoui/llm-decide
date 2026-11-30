# Spec: llm-decide

Read `STANDARDS.md` first; it applies to everything here.

## `llm-decide` — ⚖️ Verdict

**Pitch.** Ask a model a typed question and get probabilities, not prose.

**Why it exists.** One tiny project has the same idea but is built around a self-hosted
server and is not installable from a registry. Two reviewed codebases built private versions.
Cite the existing project in the README.

**Stack.** Python library.

**Scope.**
- Question types: yes or no, one of N, score on a scale. Answers as a probability per option.
- From token log-probabilities where the provider returns them; a repeated-sampling fallback where it does not, with the sample count and confidence interval reported.
- Calls run concurrently and never raise; failures come back as a typed result.
- Versioned question sets, so a judge can be changed without silently changing history.
- Calibration report (reliability curve) on a small labelled fixture set, as HTML.
- Adapter for use as the judge in `agent-trajectory-evals`.

**Out of scope.** Fine-tuning, a server, prompt optimisation.

**Acceptance.**
- Deterministic with the fake provider.
- Both paths (log-probabilities and sampling) tested against scripted provider responses.
- Calibration report generated in CI as an artifact.

**Milestones**
- [ ] M1 Question types, provider port and fake, log-probability path, CI
- [ ] M2 Sampling fallback, concurrency, typed failures, versioned question sets
- [ ] M3 Calibration report, judge adapter, README, logo and banner, ADRs
