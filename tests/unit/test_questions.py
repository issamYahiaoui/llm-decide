from __future__ import annotations

import pytest
from pydantic import TypeAdapter, ValidationError

from llm_decide.domain.prompt import render
from llm_decide.domain.questions import OneOf, Question, Scale, YesNo, label_for


def test_yes_no_keys() -> None:
    assert YesNo(id="q", text="?").keys() == ("yes", "no")


def test_one_of_uses_letters_and_maps_labels() -> None:
    q = OneOf(id="q", text="?", options=("red", "green", "blue"))
    assert q.keys() == ("A", "B", "C")
    assert label_for(q, "B") == "green"


def test_one_of_rejects_duplicates_and_too_many() -> None:
    with pytest.raises(ValidationError):
        OneOf(id="q", text="?", options=("a", "A "))
    with pytest.raises(ValidationError):
        OneOf(id="q", text="?", options=tuple(str(i) for i in range(101)))


def test_scale_is_single_digit_and_ordered() -> None:
    assert Scale(id="q", text="?", low=1, high=5).keys() == ("1", "2", "3", "4", "5")
    with pytest.raises(ValidationError):
        Scale(id="q", text="?", low=3, high=3)
    with pytest.raises(ValidationError):
        Scale(id="q", text="?", low=0, high=10)


def test_question_union_discriminates_on_kind() -> None:
    q = TypeAdapter(Question).validate_python({"kind": "scale", "id": "s", "text": "?"})
    assert isinstance(q, Scale)


def test_render_lists_keys_and_options() -> None:
    system, user = render(OneOf(id="q", text="Topic?", options=("price", "quality")), "Too dear")
    assert "Valid answer keys: A, B." in system.content
    assert "A) price" in user.content
    assert user.content.endswith("Too dear")
