"""Build the static site for Cloudflare into site/dist.

Needs build/calibration.html (`make calibrate`). Copies the demo, the walkthrough video and the
benchmark JSON, and renders the "By the numbers" table from the committed results.

    uv run python scripts/build_site.py
"""

from __future__ import annotations

import html
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from numbers_table import render  # noqa: E402

DIST = ROOT / "site/dist"
COPY = {
    "assets/demo.gif": "demo.gif",
    "assets/demo.png": "demo.png",
    "assets/logo-dark.svg": "logo.svg",
    "assets/social.png": "social.png",
    "docs/walkthrough.mp4": "walkthrough.mp4",
    "build/calibration.html": "calibration.html",
    "bench/results.json": "bench/results.json",
    "bench/stats.json": "bench/stats.json",
}


def _inline(text: str) -> str:
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(text, quote=False))


def table_html(markdown: str) -> str:
    rows = [r.strip().strip("|").split(" | ") for r in markdown.splitlines() if r.startswith("|")]
    head, body = rows[0], rows[2:]
    th = "".join(f"<th>{_inline(c)}</th>" for c in head)
    trs = "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in body)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>"


def main() -> None:
    for src in COPY:
        if not (ROOT / src).exists():
            raise SystemExit(f"missing {src}: run `make calibrate` and `make demo` first")
    if DIST.exists():
        shutil.rmtree(DIST)
    for src, dst in COPY.items():
        (DIST / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / src, DIST / dst)

    stats = json.loads((ROOT / "bench/stats.json").read_text())
    bench = json.loads((ROOT / "bench/results.json").read_text())
    template = (ROOT / "site/index.template.html").read_text()
    version = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M)
    page = template.replace("{{NUMBERS}}", table_html(render(stats, bench))).replace(
        "{{VERSION}}", version.group(1) if version else "dev"
    )
    (DIST / "index.html").write_text(page)
    shutil.copy2(ROOT / "site/404.html", DIST / "404.html")
    print(f"site built in {DIST.relative_to(ROOT)}: {sorted(p.name for p in DIST.iterdir())}")


if __name__ == "__main__":
    main()
