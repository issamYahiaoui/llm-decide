from __future__ import annotations

from llm_decide import OneOf, QuestionRef, YesNo
from llm_decide.domain.cache_key import decision_key
from llm_decide.domain.prompt import render

Q = YesNo(id="pos", text="Is it positive?")
REF = QuestionRef(
    question_id="pos", question_set="reviews", version="1.0.0", fingerprint="sha256:a"
)
OPTIONS: dict[str, object] = {"method": "auto", "samples": 20, "seed": None}


def key(**changes: object) -> str:
    args: dict[str, object] = {
        "provider": "fake",
        "model": "m",
        "prompt": render(Q, "great"),
        "question": Q,
        "ref": REF,
        "options": OPTIONS,
    }
    args.update(changes)
    return decision_key(**args)  # pyright: ignore[reportArgumentType]


def test_same_request_same_key() -> None:
    assert key() == key()
    assert len(key()) == 64
    assert int(key(), 16) >= 0


def test_every_input_changes_the_key() -> None:
    base = key()
    variants = [
        key(provider="openai"),
        key(model="m2"),
        key(prompt=render(Q, "awful")),
        key(question=OneOf(id="pos", text="Is it positive?", options=("yes", "no"))),
        key(ref=REF.model_copy(update={"version": "1.1.0"})),
        key(ref=REF.model_copy(update={"fingerprint": "sha256:b"})),
        key(ref=REF.model_copy(update={"question_set": "other"})),
        key(options={**OPTIONS, "seed": 1}),
        key(options={**OPTIONS, "method": "sampling"}),
    ]
    assert base not in variants
    assert len(set(variants)) == len(variants)


def test_option_order_does_not_matter() -> None:
    assert key(options={"seed": None, "samples": 20, "method": "auto"}) == key()
