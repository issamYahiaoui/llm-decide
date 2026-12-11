"""A decision cache on disk: one JSON file per key, written atomically.

Standard library only. Entries live at `<directory>/<first two hex chars>/<key>.json`, so a
large cache does not put every file in one directory. A file that cannot be read or parsed is a
miss, never an error, and the next successful decision overwrites it.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from pydantic import ValidationError

from llm_decide.domain.outcome import Decision


class DiskCache:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    @property
    def directory(self) -> Path:
        return self._directory

    def path_for(self, key: str) -> Path:
        if len(key) < 3 or not all(c in "0123456789abcdef" for c in key):
            raise ValueError(f"cache keys are lowercase hex, got {key!r}")
        return self._directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> Decision | None:
        try:
            return Decision.model_validate_json(self.path_for(key).read_bytes())
        except (OSError, ValidationError):
            return None

    def put(self, key: str, decision: Decision) -> None:
        """Write to a temporary file beside the entry, then rename it into place."""
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(decision.model_dump_json())
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
