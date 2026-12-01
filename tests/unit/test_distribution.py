from __future__ import annotations

import math

import pytest

from llm_decide.domain.distribution import (
    from_logprobs,
    from_samples,
    normalise_token,
    parse_answer,
    wilson_interval,
)


def test_logprobs_merge_token_variants_and_renormalise() -> None:
    alts = {
        "Yes": math.log(0.5),
        " yes": math.log(0.1),
        "No": math.log(0.2),
        "Maybe": math.log(0.2),
    }
    d = from_logprobs(alts, ("yes", "no"))
    assert d is not None
    assert d.p("yes") == pytest.approx(0.75)
    assert d.p("no") == pytest.approx(0.25)
    assert d.coverage == pytest.approx(0.8)
    assert d.top == "yes"


def test_logprobs_without_valid_keys_is_none() -> None:
    assert from_logprobs({"Maybe": -0.1}, ("yes", "no")) is None


def test_normalise_token() -> None:
    assert normalise_token(' "Yes."') == "yes"


def test_parse_answer_reads_first_word_only() -> None:
    assert parse_answer("B) because", ("A", "B")) == "b".upper()
    assert parse_answer("Probably B", ("A", "B")) is None
    assert parse_answer("", ("A", "B")) is None


def test_samples_count_and_interval() -> None:
    d = from_samples(["yes"] * 15 + ["no"] * 5 + [None] * 5, ("yes", "no"))
    assert d is not None
    assert d.samples == 20
    assert d.p("yes") == pytest.approx(0.75)
    assert d.coverage == pytest.approx(0.8)
    assert d.intervals is not None
    interval = d.intervals["yes"]
    assert interval.low < 0.75 < interval.high


def test_wilson_matches_reference_value() -> None:
    # Reference: 15/20 at 95% -> [0.5313, 0.8881]
    i = wilson_interval(15, 20)
    assert i.low == pytest.approx(0.5313, abs=1e-4)
    assert i.high == pytest.approx(0.8881, abs=1e-4)
    assert wilson_interval(0, 0).high == 1.0


def test_samples_all_invalid_is_none() -> None:
    assert from_samples([None, None], ("yes", "no")) is None


def test_expected_value_for_scale() -> None:
    d = from_logprobs({"1": math.log(0.5), "5": math.log(0.5)}, ("1", "2", "3", "4", "5"))
    assert d is not None
    assert d.expected() == pytest.approx(3.0)
