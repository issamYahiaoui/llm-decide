# 0004 Calls never raise; bounded concurrency per event loop

Status: accepted, 2026-12-01

## Context

Judges run in batches of hundreds. One rate limit or timeout should not discard the rest, and
callers should not need a try/except around every call.

## Decision

- `Decider.decide` returns `Decision | DecisionFailure`. Adapters raise `ProviderError` with a
  `FailureKind`; the use case maps it, and maps any other exception to `UNEXPECTED`.
  `asyncio.CancelledError` is not caught, so cancellation still works.
- Every provider call runs under `asyncio.timeout(timeout_s)` and a semaphore of `concurrency`
  slots shared by all decisions and all samples of one `Decider`.
- The semaphore is created per event loop (a `WeakKeyDictionary`), so the sync wrapper used by
  pytest (`TrajectoryJudge.judge_sync`) can reuse one `Decider` across `asyncio.run` calls.
- Partial sampling failures still produce a distribution from the samples that succeeded; the
  request count in `usage` includes the failed ones.

## Consequences

Callers check `outcome.ok`. Usage is reported on failures too, so cost accounting stays complete.
