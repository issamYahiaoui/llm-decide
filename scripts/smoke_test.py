"""Smoke-test the deployed site. Exits non-zero, loudly, if any check fails.

python3 scripts/smoke_test.py https://llm-decide.example.workers.dev
"""

from __future__ import annotations

import sys
import time
import urllib.request

CHECKS = [
    ("/", "text/html", b"Verdict"),
    ("/calibration.html", "text/html", b"Reliability curve"),
    ("/demo.gif", "image/gif", b"GIF8"),
    ("/walkthrough.mp4", "video/mp4", b""),
    ("/bench/results.json", "application/json", b'"paths"'),
    ("/playground/", "text/html", b"Playground"),
    ("/playground/manifest.json", "application/json", b'"wheels"'),
    ("/playground/pyodide/pyodide.asm.wasm", "application/wasm", b"\x00asm"),
    ("/ink.css", "text/css", b"--page"),
]


def fetch(url: str) -> tuple[int, str, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": "llm-decide-smoke-test"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.status, resp.headers.get("content-type", ""), resp.read(65536)


def fetch_with_retry(url: str, attempts: int = 5) -> tuple[int, str, bytes] | str:
    """A fresh deploy can take a few seconds to propagate. Returns the error text on failure."""
    error = ""
    for _ in range(attempts):
        try:
            return fetch(url)
        except OSError as exc:
            error = str(exc)
            time.sleep(3)
    return error


def main(base: str) -> int:
    failures: list[str] = []
    for path, ctype, needle in CHECKS:
        url = base.rstrip("/") + path
        result = fetch_with_retry(url)
        if isinstance(result, str):
            failures.append(f"{url}: {result}")
            continue
        status, got_type, body = result
        if status != 200 or not got_type.startswith(ctype) or needle not in body:
            failures.append(f"{url}: status {status}, type {got_type!r}, body check {needle!r}")
        else:
            print(f"ok {url}")
    for f in failures:
        print(f"SMOKE TEST FAILED {f}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
