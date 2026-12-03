"""Download the shared black and white stylesheet, its script and fonts into site/.

The files are used as published and never edited here; project rules live in site/site.css.
Run `make ink` again to pick up a newer version.

    uv run python scripts/fetch_ink.py
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://raw.githubusercontent.com/issamYahiaoui/agent-stack/main/site/"
FILES = (
    "ink.css",
    "ink.js",
    "fonts/OFL.txt",
    "fonts/dm-sans-400.woff2",
    "fonts/dm-sans-500.woff2",
    "fonts/jetbrains-mono-400.woff2",
    "fonts/outfit-500.woff2",
    "fonts/outfit-600.woff2",
)


def main() -> None:
    for name in FILES:
        req = urllib.request.Request(BASE + name, headers={"User-Agent": "llm-decide-site-build"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data: bytes = resp.read()
        dest = ROOT / "site" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        print(f"{name}: {len(data)} bytes")


if __name__ == "__main__":
    main()
