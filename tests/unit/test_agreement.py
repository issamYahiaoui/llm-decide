from __future__ import annotations

import asyncio

import pytest

from llm_decide import Decider, FakeProvider, QuestionSet, Scripted, YesNo
from llm_decide.application.calibrate import LabelledItem
from llm_decide.application.compare import compare
from llm_decide.domain.agreement import PairedAnswer, by_question, cohen_kappa, measure
from llm_decide.domain.outcome import FailureKind


def test_kappa_matches_the_textbook_example() -> None:
    # 50 items: both yes 20, A yes B no 5, A no B yes 10, both no 15 -> p_o 0.7, p_e 0.5
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    observed, expected, kappa = cohen_kappa(a, b)
    assert observed == pytest.approx(0.7)
    assert expected == pytest.approx(0.5)
    assert kappa == pytest.approx(0.4)


def test_kappa_is_one_for_identical_varied_answers() -> None:
    assert cohen_kappa(["a", "b", "c"], ["a", "b", "c"])[2] == pytest.approx(1.0)


def test_kappa_is_undefined_when_both_judges_always_give_the_same_answer() -> None:
    observed, expected, kappa = cohen_kappa(["yes"] * 4, ["yes"] * 4)
    assert (observed, expected, kappa) == (1.0, 1.0, None)


def test_kappa_needs_equal_non_empty_lists() -> None:
    with pytest.raises(ValueError, match="every item"):
        cohen_kappa(["yes"], ["yes", "no"])
    with pytest.raises(ValueError, match="at least one"):
        cohen_kappa([], [])


def _pair(qid: str, a: str, b: str, label: str = "yes") -> PairedAnswer:
    return PairedAnswer(
        item_id=f"{qid}-{a}-{b}-{label}",
        question_id=qid,
        a=a,
        b=b,
        confidence_a=0.9,
        confidence_b=0.8,
        label=label,
    )


def test_pooled_kappa_keeps_questions_apart() -> None:
    # same key "yes" on two questions: pooled, they are different categories
    pairs = [_pair("q1", "yes", "yes"), _pair("q2", "yes", "yes")]
    assert measure(pairs).kappa is None
    assert measure(pairs, pooled=True).kappa == pytest.approx(1.0)


def test_measure_reports_accuracy_per_judge_and_by_question_groups() -> None:
    pairs = [_pair("q1", "yes", "no"), _pair("q1", "no", "no", "no"), _pair("q2", "a", "a", "a")]
    overall = measure(pairs, pooled=True)
    assert overall.items == 3
    assert overall.agreement == pytest.approx(2 / 3)
    assert overall.accuracy_a == pytest.approx(1.0)
    assert overall.accuracy_b == pytest.approx(2 / 3)
    assert [q.question_id for q in by_question(pairs)] == ["q1", "q2"]
    assert by_question(pairs)[0].agreement.items == 2


def _set(version: str, *questions: YesNo) -> QuestionSet:
    return QuestionSet(name="s", version=version, questions=questions)


ITEMS = [
    LabelledItem(id=f"i{n}", question_id="pos", subject=f"subject {n}", label="yes")
    for n in range(6)
]


def test_compare_identical_versions_agree_on_every_item() -> None:
    q = YesNo(id="pos", text="Is it positive?")
    run = asyncio.run(
        compare(Decider(FakeProvider(), "m"), _set("1.0.0", q), _set("1.0.1", q), ITEMS, "m")
    )
    assert run.overall.items == 6
    assert run.overall.agreement == 1.0
    assert run.disagreements == ()
    assert run.a.question_set == "s@1.0.0"
    assert run.b.question_set == "s@1.0.1"


def test_compare_reworded_question_pairs_each_item_and_skips_missing_questions() -> None:
    old = _set("1.0.0", YesNo(id="pos", text="Is it positive?"), YesNo(id="gone", text="Old?"))
    new = _set("1.1.0", YesNo(id="pos", text="Would they recommend it?"))
    items = [*ITEMS, LabelledItem(id="g", question_id="gone", subject="s", label="no")]
    run = asyncio.run(compare(Decider(FakeProvider(), "m"), old, new, items, "m"))
    assert run.skipped_questions == ("gone",)
    assert len(run.pairs) == 6
    assert {p.item_id for p in run.pairs} == {i.id for i in ITEMS}
    assert run.overall.agreement == pytest.approx(1 - len(run.disagreements) / 6)


def test_compare_leaves_out_items_a_judge_failed_on() -> None:
    q = YesNo(id="pos", text="Is it positive?")
    provider = FakeProvider({"subject 0": Scripted(error=FailureKind.TIMEOUT)})
    run = asyncio.run(
        compare(Decider(provider, "m"), _set("1.0.0", q), _set("2.0.0", q), ITEMS, "m")
    )
    assert run.overall.items == 5
    assert len(run.a.failures) == len(run.b.failures) == 1


def test_compare_refuses_duplicate_ids_and_disjoint_sets() -> None:
    q = YesNo(id="pos", text="?")
    decider = Decider(FakeProvider(), "m")
    with pytest.raises(ValueError, match="unique"):
        asyncio.run(compare(decider, _set("1.0.0", q), _set("1.0.1", q), [ITEMS[0]] * 2, "m"))
    other = _set("2.0.0", YesNo(id="other", text="?"))
    with pytest.raises(ValueError, match="share no question"):
        asyncio.run(compare(decider, _set("1.0.0", q), other, ITEMS, "m"))
