# 0014 A token budget and progress for batches

Status: accepted, 2026-12-14

## Context

A calibration over a few hundred items with sampling is thousands of requests. With a real
provider a wrong option (a sample count of 200 instead of 20, the wrong model) is found on the
invoice, and a long batch gives no sign of life until it ends. Users asked for a hard cap and a
progress hook.

## Decision

- `Decider.decide_many` takes `budget_tokens` and `on_progress`, both keyword-only and off by
  default, so existing calls do not change. `calibrate` and the CLI (`--budget-tokens N`,
  `--progress`) pass them through.
- The budget counts input plus output tokens of finished decisions, failures included, because a
  failed request is still billed. Cached tokens are part of input tokens and are not counted twice.
- The check happens when a decision starts, after the cache lookup and before any provider call.
  An item that starts after the budget is spent becomes `DecisionFailure(kind=budget_exceeded)`
  with zero usage. A cache hit costs nothing and is still returned, so a capped run with a cache
  resumes where the last one stopped.
- It is a stop, not a reservation. The cost of a decision is only known after it, so decisions
  already running finish. With a budget, at most `concurrency` decisions run at once and each
  records its usage before the next is let in, which bounds the overshoot to what those decisions
  spend. Without a budget, scheduling is unchanged.
- `BatchTally` and `BatchProgress` are pure domain objects; the use case only asks the tally
  whether the budget is spent and records each outcome.
- The progress callback is synchronous and runs on the event loop after each decision. An
  exception in it is ignored: a broken progress display must not lose a batch's results, and
  `decide_many` keeps its promise not to raise. A negative budget is a programming error and raises
  `ValidationError` before anything is sent.

## Consequences

- The budget is per call to `decide_many`, not per `Decider`. A caller that wants one cap across
  several batches keeps the running total itself.
- Sampling decisions are the coarsest unit: one decision can be twenty requests, and it is never
  cut off half way, because a partial set of samples would change the distribution.
- A calibration stopped by the budget reports the stopped items as failures, and its ECE covers
  only the items that ran. The terminal output says how many were not sent.
