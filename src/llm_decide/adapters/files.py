"""Read and write question sets (TOML), the question lock and temperatures (JSON), fixtures."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

from pydantic import ConfigDict, TypeAdapter

from llm_decide.adapters.fake import Scripted
from llm_decide.application.calibrate import LabelledItem
from llm_decide.domain.question_set import QuestionLock, QuestionSet
from llm_decide.domain.temperature import TemperatureTable


class Fixture(LabelledItem):
    """A labelled item plus what the fake provider answers for it (`scripted`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scripted: Scripted | None = None


_fixtures = TypeAdapter(Fixture)
_script = TypeAdapter(dict[str, Scripted])


def load_script(path: str | Path) -> dict[str, Scripted]:
    """Scripted fake answers: `{"substring of the input": {"distribution": {...}}}`."""
    return _script.validate_json(Path(path).read_text())


def load_question_set(path: str | Path) -> QuestionSet:
    with Path(path).open("rb") as fh:
        return QuestionSet.model_validate(tomllib.load(fh))


def load_lock(path: str | Path) -> QuestionLock:
    path = Path(path)
    if not path.exists():
        return QuestionLock()
    return QuestionLock.model_validate_json(path.read_text())


def save_lock(lock: QuestionLock, path: str | Path) -> None:
    ordered = QuestionLock(sets=dict(sorted(lock.sets.items())))
    Path(path).write_text(ordered.model_dump_json(indent=2) + "\n")


def load_temperatures(path: str | Path) -> TemperatureTable:
    path = Path(path)
    if not path.exists():
        return TemperatureTable()
    return TemperatureTable.model_validate_json(path.read_text())


def save_temperatures(table: TemperatureTable, path: str | Path) -> None:
    ordered = TemperatureTable(
        sets={k: dict(sorted(v.items())) for k, v in sorted(table.sets.items())}
    )
    Path(path).write_text(ordered.model_dump_json(indent=2) + "\n")


def load_verified(path: str | Path, lock_path: str | Path) -> QuestionSet:
    """Load a question set and refuse it if it drifted from its locked fingerprint."""
    qs = load_question_set(path)
    load_lock(lock_path).verify(qs)
    return qs


def resolve_set(ref: str, sets_dir: str | Path) -> Path:
    """A question set file: `ref` itself if it is a path, else the `name@version` found in
    any TOML file under `sets_dir`."""
    path = Path(ref)
    if path.suffix == ".toml" or path.is_file():
        return path
    if "@" not in ref:
        raise ValueError(f"{ref!r} is neither a TOML file nor a name@version")
    for candidate in sorted(Path(sets_dir).rglob("*.toml")):
        with candidate.open("rb") as fh:
            data = tomllib.load(fh)
        if f"{data.get('name')}@{data.get('version')}" == ref:
            return candidate
    raise ValueError(f"no question set {ref} under {sets_dir}")


def load_fixtures(path: str | Path) -> list[Fixture]:
    return [
        _fixtures.validate_json(line)
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


def dump_json(data: object, path: Path) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
