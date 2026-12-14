"""Progress and a token budget for a batch of decisions. Pure: no I/O, no clock."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from llm_decide.domain.outcome import Decision, Outcome


class BatchProgress(BaseModel):
    """A snapshot of a batch, taken each time one decision finishes."""

    model_config = ConfigDict(frozen=True)

    done: int
    total: int
    failed: int
    cached: int
    tokens: int  # input plus output tokens spent by finished decisions
    budget_tokens: int | None = None

    @property
    def remaining(self) -> int:
        return self.total - self.done


class BatchTally:
    """Counts finished decisions and the tokens they spent against an optional cap.

    The cap is checked before a decision starts. Decisions already running when it is reached
    still finish, so the final spend can pass the cap by what those decisions use.
    """

    def __init__(self, total: int, budget_tokens: int | None) -> None:
        self._total = total
        self._budget = budget_tokens
        self._done = 0
        self._failed = 0
        self._cached = 0
        self._tokens = 0

    @property
    def budget_tokens(self) -> int | None:
        return self._budget

    @property
    def tokens(self) -> int:
        return self._tokens

    @property
    def exhausted(self) -> bool:
        return self._budget is not None and self._tokens >= self._budget

    def record(self, outcome: Outcome) -> BatchProgress:
        self._done += 1
        self._tokens += outcome.usage.input_tokens + outcome.usage.output_tokens
        if isinstance(outcome, Decision):
            self._cached += outcome.cached
        else:
            self._failed += 1
        return self.progress()

    def progress(self) -> BatchProgress:
        return BatchProgress(
            done=self._done,
            total=self._total,
            failed=self._failed,
            cached=self._cached,
            tokens=self._tokens,
            budget_tokens=self._budget,
        )
