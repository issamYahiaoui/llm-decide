from __future__ import annotations

import asyncio
import math

import pytest

from llm_decide import (
    DecideOptions,
    Decider,
    Decision,
    DecisionFailure,
    DecisionRequest,
    FailureKind,
    FakeProvider,
    OneOf,
    QuestionSet,
    Scripted,
    YesNo,
)
from llm_decide.application.ports import Completion, CompletionRequest

Q = YesNo(id="pos", text="Is it positive?")


def ok(outcome: object) -> Decision:
    assert isinstance(outcome, Decision), outcome
    return outcome


def failed(outcome: object) -> DecisionFailure:
    assert isinstance(outcome, DecisionFailure), outcome
    return outcome


async def test_logprob_path_reads_scripted_alternatives() -> None:
    fake = FakeProvider(
        {
            "great": Scripted(
                logprobs={"Yes": math.log(0.6), "yes": math.log(0.2), "No": math.log(0.1)}
            )
        }
    )
    d = ok(await Decider(fake, "m").decide(Q, "great phone"))
    assert d.distribution.method == "logprobs"
    assert d.distribution.p("yes") == pytest.approx(0.8 / 0.9)
    assert d.distribution.coverage == pytest.approx(0.9)
    assert d.answer == "yes"
    assert d.usage.requests == 1
    (req,) = fake.requests
    assert req.max_tokens == 1
    assert req.top_logprobs == 20
    assert req.temperature == 0.0


async def test_sampling_path_reads_scripted_completions() -> None:
    fake = FakeProvider({"meh": Scripted(text="No")}, supports_logprobs=False)
    d = ok(await Decider(fake, "m", DecideOptions(samples=10)).decide(Q, "meh"))
    assert d.distribution.method == "sampling"
    assert d.distribution.p("no") == 1.0
    assert d.distribution.samples == 10
    assert d.usage.requests == 10
    assert all(r.top_logprobs is None for r in fake.requests)


async def test_sampling_is_deterministic_with_seed() -> None:
    script = {"x": Scripted(distribution={"yes": 0.7, "no": 0.3})}
    opts = DecideOptions(method="sampling", samples=50, seed=3)
    a = ok(await Decider(FakeProvider(script), "m", opts).decide(Q, "x"))
    b = ok(await Decider(FakeProvider(script), "m", opts).decide(Q, "x"))
    assert a.distribution == b.distribution
    assert 0.5 < a.distribution.p("yes") < 0.9


async def test_auto_falls_back_to_sampling_when_logprobs_miss_keys() -> None:
    fake = FakeProvider({"x": Scripted(logprobs={"Maybe": -0.1}, text="yes")})
    d = ok(await Decider(fake, "m", DecideOptions(samples=4)).decide(Q, "x"))
    assert d.distribution.method == "sampling"
    assert d.usage.requests == 5  # one logprob attempt + four samples


async def test_forced_logprobs_without_valid_keys_is_a_failure() -> None:
    fake = FakeProvider({"x": Scripted(logprobs={"Maybe": -0.1})})
    f = failed(await Decider(fake, "m", DecideOptions(method="logprobs")).decide(Q, "x"))
    assert f.kind is FailureKind.NO_VALID_ANSWER
    assert f.usage.requests == 1


async def test_unparseable_samples_are_a_typed_failure() -> None:
    fake = FakeProvider({"x": Scripted(text="I cannot say")}, supports_logprobs=False)
    f = failed(await Decider(fake, "m", DecideOptions(samples=3)).decide(Q, "x"))
    assert f.kind is FailureKind.NO_VALID_ANSWER


async def test_provider_errors_come_back_typed() -> None:
    fake = FakeProvider({"x": Scripted(error=FailureKind.RATE_LIMITED)})
    f = failed(await Decider(fake, "m").decide(Q, "x"))
    assert f.kind is FailureKind.RATE_LIMITED
    f = failed(await Decider(fake, "m", DecideOptions(method="sampling", samples=2)).decide(Q, "x"))
    assert f.kind is FailureKind.RATE_LIMITED
    assert "all 2 samples failed" in f.message


async def test_timeout_is_typed() -> None:
    fake = FakeProvider(delay_s=0.2)
    f = failed(await Decider(fake, "m", DecideOptions(timeout_s=0.01)).decide(Q, "x"))
    assert f.kind is FailureKind.TIMEOUT


class Exploding:
    name = "boom"
    supports_logprobs = True

    async def complete(self, request: CompletionRequest) -> Completion:
        raise RuntimeError("bug in adapter")


async def test_unexpected_exceptions_never_escape() -> None:
    f = failed(await Decider(Exploding(), "m").decide(Q, "x"))
    assert f.kind is FailureKind.UNEXPECTED
    assert "bug in adapter" in f.message


class Counting:
    name = "counting"
    supports_logprobs = True

    def __init__(self) -> None:
        self.in_flight = 0
        self.peak = 0

    async def complete(self, request: CompletionRequest) -> Completion:
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        await asyncio.sleep(0.005)
        self.in_flight -= 1
        return Completion(text="yes", first_token_logprobs={"yes": -0.1, "no": -2.4})


async def test_decide_many_is_concurrent_bounded_and_ordered() -> None:
    provider = Counting()
    decider = Decider(provider, "m", DecideOptions(concurrency=3))
    subjects = [f"s{i}" for i in range(12)]
    outcomes = await decider.decide_many([DecisionRequest(question=Q, subject=s) for s in subjects])
    assert [o.ok for o in outcomes] == [True] * 12
    assert provider.peak == 3


async def test_decide_in_set_records_version_and_fingerprint() -> None:
    qs = QuestionSet(name="s", version="2.1.0", questions=(Q,))
    d = ok(await Decider(FakeProvider(), "m").decide_in_set(qs, "pos", "x"))
    assert (d.ref.question_set, d.ref.version, d.ref.fingerprint) == ("s", "2.1.0", qs.fingerprint)
    f = failed(await Decider(FakeProvider(), "m").decide_in_set(qs, "nope", "x"))
    assert f.kind is FailureKind.INVALID_REQUEST


async def test_one_of_answer_label() -> None:
    q = OneOf(id="t", text="Topic?", options=("price", "quality"))
    fake = FakeProvider({"x": Scripted(distribution={"A": 0.2, "B": 0.8})})
    d = ok(await Decider(fake, "m").decide(q, "x"))
    assert (d.answer, d.answer_label) == ("B", "quality")


def test_fake_is_deterministic_for_unscripted_prompts() -> None:
    async def run() -> Decision:
        return ok(await Decider(FakeProvider(), "m").decide(Q, "anything"))

    assert asyncio.run(run()).distribution == asyncio.run(run()).distribution
