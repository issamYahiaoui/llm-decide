from __future__ import annotations

import pytest
from pydantic import ValidationError

from llm_decide.domain.question_set import QuestionLock, QuestionSet, QuestionSetDriftError
from llm_decide.domain.questions import YesNo


def make(text: str = "Is it good?", version: str = "1.0.0") -> QuestionSet:
    return QuestionSet(name="s", version=version, questions=(YesNo(id="good", text=text),))


def test_fingerprint_is_stable_and_content_sensitive() -> None:
    assert make().fingerprint == make().fingerprint
    assert make().fingerprint != make("Is it bad?").fingerprint
    assert make().fingerprint.startswith("sha256:")


def test_lock_catches_edit_without_version_bump() -> None:
    lock = QuestionLock().with_set(make())
    with pytest.raises(QuestionSetDriftError, match="Bump the version"):
        lock.verify(make("Is it really good?"))


def test_lock_accepts_edit_with_version_bump() -> None:
    lock = QuestionLock().with_set(make()).with_set(make("Is it really good?", "1.1.0"))
    assert set(lock.sets) == {"s@1.0.0", "s@1.1.0"}


def test_duplicate_ids_rejected() -> None:
    with pytest.raises(ValidationError):
        QuestionSet(name="s", version="1.0.0", questions=(YesNo(id="a", text="?"),) * 2)


def test_get_unknown_question() -> None:
    with pytest.raises(KeyError):
        make().get("missing")
