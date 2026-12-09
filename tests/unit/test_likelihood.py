"""Label likelihood: scoring each option by its full label instead of its first token."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from llm_decide import (
    DecideOptions,
    Decider,
    Decision,
    DecisionFailure,
    FailureKind,
    FakeProvider,
    OneOf,
    Scripted,
    YesNo,
)
from llm_decide.domain.distribution import from_label_logprobs
from llm_decide.domain.prompt import continuations, render_for_scoring

LABELS = ("billing dispute", "billing question", "shipping delay")
Q = OneOf(id="topic", text="What is the ticket about?", options=LABELS)


def test_softmax_over_summed_label_logprobs() -> None:
    d = from_label_logprobs([math.log(0.3), math.log(0.1), math.log(0.1)], ["A", "B", "C"])
    assert d.method == "likelihood"
    assert d.probabilities == pytest.approx({"A": 0.6, "B": 0.2, "C": 0.2})
    assert d.coverage == pytest.approx(0.5)


def test_tiny_label_probabilities_do_not_underflow() -> None:
    d = from_label_logprobs([-800.0, -801.0], ["A", "B"])
    assert d.p("A") == pytest.approx(1 / (1 + math.exp(-1)))
    assert d.coverage == 0.0


def test_label_scores_must_match_keys_and_be_finite() -> None:
    with pytest.raises(ValueError, match="2 label scores for 3 keys"):
        from_label_logprobs([0.0, 0.0], ["A", "B", "C"])
    with pytest.raises(ValueError, match="finite"):
        from_label_logprobs([0.0, float("-inf")], ["A", "B"])


def test_one_of_takes_up_to_100_options_with_keys_past_z() -> None:
    q = OneOf(id="many", text="Which?", options=tuple(f"option {i}" for i in range(100)))
    keys = q.keys()
    assert keys[:2] == ("A", "B")
    assert keys[25:28] == ("Z", "AA", "AB")
    assert keys[-1] == "CV"
    assert len(set(keys)) == 100
    with pytest.raises(ValidationError):
        OneOf(id="many", text="Which?", options=tuple(f"o{i}" for i in range(101)))


def test_scoring_prompt_lists_labels_and_ends_where_the_answer_starts() -> None:
    prompt = render_for_scoring(Q, "I was charged twice.")
    assert prompt.endswith("Input:\nI was charged twice.\n\nAnswer:")
    assert "- billing dispute\n- billing question\n- shipping delay" in prompt
    assert continuations(Q) == (" billing dispute", " billing question", " shipping delay")
    assert continuations(YesNo(id="x", text="?")) == (" yes", " no")


def scripted_fake() -> FakeProvider:
    scores = {"billing dispute": -1.0, "billing question": -2.5, "shipping delay": -6.0}
    return FakeProvider({"charged twice": Scripted(label_logprobs=scores)})


async def test_likelihood_method_scores_full_labels() -> None:
    fake = scripted_fake()
    decider = Decider(fake, "m", DecideOptions(method="likelihood"), scorer=fake)
    outcome = await decider.decide(Q, "I was charged twice.")
    assert isinstance(outcome, Decision)
    assert outcome.distribution.method == "likelihood"
    assert outcome.answer == "A"
    assert outcome.answer_label == "billing dispute"
    weights = [math.exp(-1.0), math.exp(-2.5), math.exp(-6.0)]
    assert outcome.distribution.p("B") == pytest.approx(weights[1] / sum(weights))
    assert outcome.usage.requests == 1
    assert fake.requests == []  # no chat request: one scoring request covers every option
    assert fake.score_requests[0].continuations == continuations(Q)


async def test_likelihood_is_deterministic_with_the_fake() -> None:
    fake = FakeProvider()
    decider = Decider(fake, "m", DecideOptions(method="likelihood"), scorer=fake)
    first = await decider.decide(Q, "where is my parcel")
    second = await decider.decide(Q, "where is my parcel")
    assert isinstance(first, Decision)
    assert isinstance(second, Decision)
    assert first.distribution == second.distribution


async def test_auto_uses_the_scorer_when_one_is_given() -> None:
    fake = scripted_fake()
    outcome = await Decider(fake, "m", scorer=fake).decide(Q, "charged twice")
    assert isinstance(outcome, Decision)
    assert outcome.distribution.method == "likelihood"


async def test_likelihood_without_a_scorer_is_an_invalid_request() -> None:
    outcome = await Decider(FakeProvider(), "m", DecideOptions(method="likelihood")).decide(Q, "x")
    assert isinstance(outcome, DecisionFailure)
    assert outcome.kind is FailureKind.INVALID_REQUEST
    assert "label scorer" in outcome.message


async def test_scorer_errors_come_back_as_typed_failures() -> None:
    fake = FakeProvider({"boom": Scripted(error=FailureKind.RATE_LIMITED)})
    outcome = await Decider(fake, "m", DecideOptions(method="likelihood"), scorer=fake).decide(
        Q, "boom"
    )
    assert isinstance(outcome, DecisionFailure)
    assert outcome.kind is FailureKind.RATE_LIMITED
    assert outcome.usage.requests == 1


async def test_scorer_timeout_is_a_timeout_failure() -> None:
    fake = FakeProvider(delay_s=0.2)
    options = DecideOptions(method="likelihood", timeout_s=0.01)
    outcome = await Decider(fake, "m", options, scorer=fake).decide(Q, "x")
    assert isinstance(outcome, DecisionFailure)
    assert outcome.kind is FailureKind.TIMEOUT


MANY = OneOf(id="many", text="Which product?", options=tuple(f"product {i}" for i in range(30)))


async def test_more_than_20_options_sample_under_auto() -> None:
    outcome = await Decider(FakeProvider(), "m", DecideOptions(samples=5, seed=0)).decide(MANY, "x")
    assert isinstance(outcome, Decision)
    assert outcome.distribution.method == "sampling"
    assert len(outcome.distribution.probabilities) == 30


async def test_more_than_20_options_cannot_use_first_token_logprobs() -> None:
    fake = FakeProvider()
    outcome = await Decider(fake, "m", DecideOptions(method="logprobs")).decide(MANY, "x")
    assert isinstance(outcome, DecisionFailure)
    assert outcome.kind is FailureKind.INVALID_REQUEST
    assert fake.requests == []


async def test_more_than_20_options_score_by_likelihood() -> None:
    fake = FakeProvider()
    outcome = await Decider(fake, "m", DecideOptions(method="likelihood"), scorer=fake).decide(
        MANY, "x"
    )
    assert isinstance(outcome, Decision)
    assert len(outcome.distribution.probabilities) == 30
    assert outcome.distribution.probabilities.keys() == set(MANY.keys())
