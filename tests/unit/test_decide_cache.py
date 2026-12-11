"""The Decider with a cache: hits make no provider request; failures are never stored."""

from __future__ import annotations

import math

from llm_decide import (
    DecideOptions,
    Decider,
    Decision,
    DecisionFailure,
    DecisionRequest,
    FailureKind,
    FakeProvider,
    QuestionSet,
    Scripted,
    YesNo,
)

Q = YesNo(id="pos", text="Is it positive?")


class MemoryCache:
    def __init__(self) -> None:
        self.entries: dict[str, Decision] = {}

    def get(self, key: str) -> Decision | None:
        return self.entries.get(key)

    def put(self, key: str, decision: Decision) -> None:
        self.entries[key] = decision


class BrokenCache:
    def get(self, key: str) -> Decision | None:
        raise OSError("disk gone")

    def put(self, key: str, decision: Decision) -> None:
        raise OSError("disk gone")


def requests(fake: FakeProvider) -> int:
    return len(fake.requests) + len(fake.score_requests)


async def test_second_identical_run_makes_no_provider_request() -> None:
    fake = FakeProvider({"great": Scripted(distribution={"yes": 0.8, "no": 0.2})})
    cache = MemoryCache()
    decider = Decider(fake, "m", cache=cache)
    batch = [DecisionRequest(question=Q, subject=s) for s in ("great", "fine", "bad")]

    first = await decider.decide_many(batch)
    made = requests(fake)
    second = await decider.decide_many(batch)

    assert made == 3
    assert requests(fake) == made
    assert len(cache.entries) == 3
    for a, b in zip(first, second, strict=True):
        assert isinstance(a, Decision)
        assert isinstance(b, Decision)
        assert not a.cached
        assert b.cached
        assert b.usage.requests == 0
        assert b.distribution == a.distribution
        assert b.answer == a.answer


async def test_sampling_hit_skips_every_sample() -> None:
    fake = FakeProvider(supports_logprobs=False)
    decider = Decider(fake, "m", DecideOptions(samples=10, seed=3), cache=MemoryCache())
    first = await decider.decide(Q, "fine")
    second = await decider.decide(Q, "fine")
    assert isinstance(first, Decision)
    assert first.usage.requests == 10
    assert isinstance(second, Decision)
    assert second.cached
    assert len(fake.requests) == 10


async def test_new_question_set_version_misses() -> None:
    fake = FakeProvider()
    cache = MemoryCache()
    decider = Decider(fake, "m", cache=cache)
    v1 = QuestionSet(name="reviews", version="1.0.0", questions=(Q,))
    v2 = v1.model_copy(update={"version": "1.1.0"})

    await decider.decide_in_set(v1, "pos", "great")
    hit = await decider.decide_in_set(v1, "pos", "great")
    miss = await decider.decide_in_set(v2, "pos", "great")

    assert isinstance(hit, Decision)
    assert hit.cached
    assert hit.ref.version == "1.0.0"
    assert isinstance(miss, Decision)
    assert not miss.cached
    assert miss.ref.version == "1.1.0"
    assert len(fake.requests) == 2


async def test_other_model_or_options_miss() -> None:
    fake = FakeProvider()
    cache = MemoryCache()
    await Decider(fake, "m", cache=cache).decide(Q, "great")
    await Decider(fake, "m2", cache=cache).decide(Q, "great")
    await Decider(fake, "m", DecideOptions(method="sampling"), cache=cache).decide(Q, "great")
    assert len(cache.entries) == 3


async def test_failures_are_not_cached() -> None:
    fake = FakeProvider({"x": Scripted(error=FailureKind.RATE_LIMITED)})
    cache = MemoryCache()
    decider = Decider(fake, "m", cache=cache)
    assert isinstance(await decider.decide(Q, "x"), DecisionFailure)
    assert isinstance(await decider.decide(Q, "x"), DecisionFailure)
    assert cache.entries == {}
    assert len(fake.requests) == 2


async def test_broken_cache_never_fails_a_decision() -> None:
    fake = FakeProvider({"great": Scripted(logprobs={"yes": math.log(0.9), "no": math.log(0.1)})})
    outcome = await Decider(fake, "m", cache=BrokenCache()).decide(Q, "great")
    assert isinstance(outcome, Decision)
    assert outcome.answer == "yes"
    assert not outcome.cached
