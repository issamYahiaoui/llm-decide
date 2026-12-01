"""Versioned question sets.

A question set is a named, versioned list of questions. Its fingerprint is a hash of the
questions' content. A lock maps `name@version` to the fingerprint that version was released
with, so editing a question without bumping the version is caught instead of silently
changing what past results meant.
"""

from __future__ import annotations

import hashlib
import json

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm_decide.domain.questions import Question


class QuestionSetDriftError(Exception):
    """A question set's content changed but its version did not."""


class QuestionSet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    questions: tuple[Question, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> QuestionSet:
        ids = [q.id for q in self.questions]
        if len(set(ids)) != len(ids):
            raise ValueError("question ids must be unique within a set")
        return self

    @property
    def key(self) -> str:
        return f"{self.name}@{self.version}"

    @property
    def fingerprint(self) -> str:
        canonical = json.dumps(
            [q.model_dump(mode="json") for q in self.questions],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()

    def get(self, question_id: str) -> Question:
        for q in self.questions:
            if q.id == question_id:
                return q
        raise KeyError(f"{self.key} has no question {question_id!r}")


class QuestionLock(BaseModel):
    """`name@version` -> fingerprint, committed next to the question sets."""

    model_config = ConfigDict(extra="forbid")

    sets: dict[str, str] = Field(default_factory=dict)

    def verify(self, qs: QuestionSet) -> None:
        """Raise if this version was locked with different content."""
        locked = self.sets.get(qs.key)
        if locked is not None and locked != qs.fingerprint:
            raise QuestionSetDriftError(
                f"{qs.key} changed since it was locked ({locked[:19]}... -> "
                f"{qs.fingerprint[:19]}...). Bump the version instead of editing it in place."
            )

    def with_set(self, qs: QuestionSet) -> QuestionLock:
        """Return a lock that also records `qs`. Refuses to overwrite a drifted entry."""
        self.verify(qs)
        return QuestionLock(sets={**self.sets, qs.key: qs.fingerprint})
