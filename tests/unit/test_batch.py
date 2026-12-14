"""Batches with a token budget and a progress callback."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from llm_decide import (
    BatchProgress,
    DecideOptions,
    Decider,
    Decision,
    DecisionFailure,
    DecisionRequest,
    FailureKind,
    FakeProvider,
    Usage,
    YesNo,
)
from llm_decide.domain.batch import BatchTally
from llm_decide.domain.distribution import from_logprobs
from llm_decide.domain.outcome import QuestionRef

Q = YesNo(id="pos", text="Is it positive?")
SUBJECTS = [f"review number {i}" for i in range(6)]


def batch() -> list[DecisionRequest]:
    return [DecisionRequest(question=Q, subject=s) for s in SUBJECTS]


def tokens(outcome: Decision | DecisionFailure) -> int:
    return outcome.usage.input_tokens + outcome.usage.output_tokens


class MemoryCache:
    def __init__(self) -> None:
        self.entries: dict[str, Decision] = {}

    def get(self, key: str) -> Decision | None:
        return self.entries.get(key)

    def put(self, key: str, decision: Decision) -> None:
        self.entries[key] = decision


async def per_decision_tokens() -> int:
    outcome = await Decider(FakeProvider(), "m").decide(Q, SUBJECTS[0])
    return tokens(outcome)


async def test_spent_budget_fails_items_not_started_without_a_request() -> None:
    each = await per_decision_tokens()
    fake = FakeProvider()
    decider = Decider(fake, "m", DecideOptions(concurrency=1))
    outcomes = await decider.decide_many(batch(), budget_tokens=2 * each)
    assert [o.ok for o in outcomes] == [True, True, False, False, False, False]
    assert len(fake.requests) == 2
    for o in outcomes[2:]:
        assert isinstance(o, DecisionFailure)
        assert o.kind is FailureKind.BUDGET_EXCEEDED
        assert o.usage == Usage()
        assert f"budget of {2 * each}" in o.message


async def test_budget_is_checked_before_each_start_not_reserved() -> None:
    each = await per_decision_tokens()
    decider = Decider(FakeProvider(), "m", DecideOptions(concurrency=1))
    outcomes = await decider.decide_many(batch(), budget_tokens=2 * each - 1)
    assert [o.ok for o in outcomes] == [True, True, False, False, False, False]
    assert sum(tokens(o) for o in outcomes) == 2 * each  # passes the cap by the last decision


async def test_running_decisions_finish_when_the_budget_is_reached() -> None:
    fake = FakeProvider(delay_s=0.01)
    decider = Decider(fake, "m", DecideOptions(concurrency=3))
    outcomes = await decider.decide_many(batch(), budget_tokens=1)
    assert [o.ok for o in outcomes] == [True, True, True, False, False, False]
    assert len(fake.requests) == 3


async def test_zero_budget_sends_nothing() -> None:
    fake = FakeProvider()
    outcomes = await Decider(fake, "m").decide_many(batch(), budget_tokens=0)
    assert all(isinstance(o, DecisionFailure) for o in outcomes)
    assert fake.requests == []


async def test_without_a_budget_nothing_is_stopped() -> None:
    outcomes = await Decider(FakeProvider(), "m").decide_many(batch())
    assert all(o.ok for o in outcomes)


async def test_cache_still_answers_once_the_budget_is_spent() -> None:
    cache = MemoryCache()
    await Decider(FakeProvider(), "m", cache=cache).decide_many(batch()[:3])
    fake = FakeProvider()
    outcomes = await Decider(fake, "m", cache=cache).decide_many(batch(), budget_tokens=0)
    assert [o.ok for o in outcomes] == [True, True, True, False, False, False]
    assert all(isinstance(o, Decision) and o.cached for o in outcomes[:3])
    assert fake.requests == []


async def test_negative_budget_is_rejected_before_any_request() -> None:
    fake = FakeProvider()
    with pytest.raises(ValidationError):
        await Decider(fake, "m").decide_many(batch(), budget_tokens=-1)
    assert fake.requests == []


async def test_progress_reports_each_finished_decision() -> None:
    each = await per_decision_tokens()
    seen: list[BatchProgress] = []
    decider = Decider(FakeProvider(), "m", DecideOptions(concurrency=1))
    outcomes = await decider.decide_many(batch(), budget_tokens=each, on_progress=seen.append)
    assert [p.done for p in seen] == [1, 2, 3, 4, 5, 6]
    last = seen[-1]
    assert (last.total, last.failed, last.cached, last.remaining) == (6, 5, 0, 0)
    assert last.tokens == sum(tokens(o) for o in outcomes)
    assert last.budget_tokens == each


async def test_a_failing_progress_callback_does_not_lose_results() -> None:
    def broken(progress: BatchProgress) -> None:
        raise RuntimeError("display gone")

    outcomes = await Decider(FakeProvider(), "m").decide_many(batch(), on_progress=broken)
    assert all(o.ok for o in outcomes)


def test_tally_counts_failures_cache_hits_and_tokens() -> None:
    ref = QuestionRef(question_id="pos")
    dist = from_logprobs({"yes": -0.1, "no": -2.4}, ["yes", "no"])
    assert dist is not None
    hit = Decision(
        ref=ref,
        model="m",
        distribution=dist,
        answer="yes",
        answer_label="yes",
        usage=Usage(),
        duration_ms=0,
        cached=True,
    )
    miss = DecisionFailure(
        ref=ref,
        model="m",
        kind=FailureKind.TIMEOUT,
        message="slow",
        usage=Usage(requests=1, input_tokens=7, output_tokens=3),
        duration_ms=0,
    )
    tally = BatchTally(total=3, budget_tokens=10)
    assert not tally.exhausted
    tally.record(hit)
    progress = tally.record(miss)
    assert (progress.done, progress.failed, progress.cached, progress.tokens) == (2, 1, 1, 10)
    assert progress.remaining == 1
    assert tally.exhausted
    assert not BatchTally(total=1, budget_tokens=None).exhausted
