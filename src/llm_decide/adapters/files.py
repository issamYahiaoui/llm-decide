"""Read and write question sets (TOML), the question lock (JSON) and fixtures (JSONL)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

from pydantic import ConfigDict, TypeAdapter

from llm_decide.adapters.fake import Scripted
from llm_decide.application.calibrate import LabelledItem
from llm_decide.domain.question_set import QuestionLock, QuestionSet


class Fixture(LabelledItem):
    """A labelled item plus what the fake provider answers for it (`scripted`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scripted: Scripted | None = None


_fixtures = TypeAdapter(Fixture)


def load_question_set(path: Path) -> QuestionSet:
    with path.open("rb") as fh:
        return QuestionSet.model_validate(tomllib.load(fh))


def load_lock(path: Path) -> QuestionLock:
    if not path.exists():
        return QuestionLock()
    return QuestionLock.model_validate_json(path.read_text())


def save_lock(lock: QuestionLock, path: Path) -> None:
    ordered = QuestionLock(sets=dict(sorted(lock.sets.items())))
    path.write_text(ordered.model_dump_json(indent=2) + "\n")


def load_verified(path: Path, lock_path: Path) -> QuestionSet:
    """Load a question set and refuse it if it drifted from its locked fingerprint."""
    qs = load_question_set(path)
    load_lock(lock_path).verify(qs)
    return qs


def load_fixtures(path: Path) -> list[Fixture]:
    return [_fixtures.validate_json(line) for line in path.read_text().splitlines() if line.strip()]


def dump_json(data: object, path: Path) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
