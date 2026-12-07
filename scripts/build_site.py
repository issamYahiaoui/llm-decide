"""Build the static site for Cloudflare into site/dist.

Needs build/calibration.json (`make calibrate`). Copies the demo, the walkthrough video, the
benchmark JSON and the shared stylesheet, renders every page with the same head, header and
footer, the "By the numbers" table from the committed results, and the browser playground.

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

from build_playground import main as build_playground  # noqa: E402
from numbers_table import load_optional, render  # noqa: E402

from llm_decide.adapters.html_report import Chrome, render_report  # noqa: E402
from llm_decide.application.calibrate import CalibrationRun  # noqa: E402

DIST = ROOT / "site/dist"
COPY = {
    "assets/demo.gif": "demo.gif",
    "assets/demo.png": "demo.png",
    "site/logo.svg": "logo.svg",
    "site/ink.css": "ink.css",
    "site/ink.js": "ink.js",
    "site/site.css": "site.css",
    "assets/social.png": "social.png",
    "docs/walkthrough.mp4": "walkthrough.mp4",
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
    return (
        '<figure class="block"><figcaption>By the numbers</figcaption><div class="scroll">'
        f'<table class="data"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>'
        "</div></figure>"
    )


def chrome(version: str) -> Chrome:
    part = ROOT / "site/partials"
    return Chrome(
        head=(part / "head.html").read_text(),
        header=(part / "header.html").read_text(),
        footer=(part / "footer.html").read_text().replace("{{VERSION}}", version),
    )


def page(template: Path, parts: Chrome, values: dict[str, str]) -> str:
    text = template.read_text()
    for key, value in {"HEAD": parts.head, "HEADER": parts.header, "FOOTER": parts.footer}.items():
        text = text.replace("{{" + key + "}}", value)
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    if "{{" in text:
        raise SystemExit(f"{template}: unfilled placeholder")
    return text


def main() -> None:
    for src in [*COPY, "build/calibration.json"]:
        if not (ROOT / src).exists():
            raise SystemExit(f"missing {src}: run `make calibrate` and `make demo` first")
    if DIST.exists():
        shutil.rmtree(DIST)
    for src, dst in COPY.items():
        (DIST / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / src, DIST / dst)
    shutil.copytree(ROOT / "site/fonts", DIST / "fonts")

    stats = json.loads((ROOT / "bench/stats.json").read_text())
    bench = json.loads((ROOT / "bench/results.json").read_text())
    match = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M)
    version = match.group(1) if match else "dev"
    parts = chrome(version)
    values = {
        "NUMBERS": table_html(render(stats, bench, load_optional("calibration-real.json"))),
        "VERSION": version,
    }
    (DIST / "index.html").write_text(page(ROOT / "site/index.template.html", parts, values))
    (DIST / "404.html").write_text(page(ROOT / "site/404.html", parts, values))
    run = CalibrationRun.model_validate_json((ROOT / "build/calibration.json").read_text())
    (DIST / "calibration.html").write_text(render_report(run, chrome=parts))

    build_playground()
    playground = page(ROOT / "site/playground/index.html", parts, values)
    (DIST / "playground/index.html").write_text(playground)
    print(f"site built in {DIST.relative_to(ROOT)}: {sorted(p.name for p in DIST.iterdir())}")


if __name__ == "__main__":
    main()
