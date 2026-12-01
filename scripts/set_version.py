"""Write a release version into pyproject.toml and the package. Called by semantic-release.

python3 scripts/set_version.py 0.2.0
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    ROOT / "pyproject.toml": re.compile(r'^version = "[^"]+"', re.M),
    ROOT / "src/llm_decide/__init__.py": re.compile(r'^__version__ = "[^"]+"', re.M),
}


def main(version: str) -> None:
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise SystemExit(f"not a release version: {version}")
    for path, pattern in FILES.items():
        text = path.read_text()
        prefix = "version" if path.suffix == ".toml" else "__version__"
        updated, count = pattern.subn(f'{prefix} = "{version}"', text, count=1)
        if count != 1:
            raise SystemExit(f"no version line in {path}")
        path.write_text(updated)
        print(f"{path.relative_to(ROOT)} -> {version}")


if __name__ == "__main__":
    main(sys.argv[1])
