"""Check a built wheel before it goes to PyPI.

PyPI renders the long description without the repository around it, so a relative link or
image there is broken on the project page. This reads the wheel's METADATA and fails when:

- the version differs from `pyproject.toml`,
- the long description is missing or not Markdown,
- any link or image in it is still relative, or a GitHub-only theme fragment is left.

Usage: python scripts/check_dist.py dist/llm_decide-*.whl
"""

from __future__ import annotations

import re
import sys
import tomllib
import zipfile
from email.message import Message
from email.parser import Parser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RELATIVE_SRC = re.compile(r'src="(?!https?://)([^"]+)"')
RELATIVE_LINK = re.compile(r"\]\((?!https?://|#|mailto:)([^)\s]+)\)")
THEME_FRAGMENT = re.compile(r"#gh-(?:light|dark)-mode-only")


def read_metadata(wheel: Path) -> Message:
    with zipfile.ZipFile(wheel) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        return Parser().parsestr(archive.read(name).decode())


def problems(metadata: Message, expected_version: str) -> list[str]:
    found: list[str] = []
    if metadata["Version"] != expected_version:
        found.append(f"version {metadata['Version']} != pyproject {expected_version}")
    if not (metadata["Description-Content-Type"] or "").startswith("text/markdown"):
        found.append("long description is not text/markdown")
    body = metadata.get_payload()
    if not isinstance(body, str) or not body.strip():
        return [*found, "long description is empty"]
    found += [f"relative image: {m}" for m in RELATIVE_SRC.findall(body)]
    found += [f"relative link: {m}" for m in RELATIVE_LINK.findall(body)]
    if THEME_FRAGMENT.search(body):
        found.append("GitHub-only theme fragment left in the long description")
    return found


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    found = problems(read_metadata(Path(argv[0])), version)
    for problem in found:
        print(f"check_dist: {problem}", file=sys.stderr)
    if not found:
        print(f"check_dist: {Path(argv[0]).name} is ready for PyPI")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
