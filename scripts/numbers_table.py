"""Render the README "By the numbers" table from the JSON files in bench/.

bench/stats.json and bench/results.json are always present; bench/calibration-real.json exists
once CI has run a real-model calibration.

uv run python scripts/numbers_table.py           # rewrite the block in README.md
uv run python scripts/numbers_table.py --check   # fail if README.md is out of date
uv run python scripts/numbers_table.py --check --fresh fresh.json
    # also fail if a fresh stats run disagrees on the deterministic numbers
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
START, END = "<!-- NUMBERS:START -->", "<!-- NUMBERS:END -->"
# Numbers that must not differ between the committed stats and a fresh run.
DETERMINISTIC = ("loc_source", "loc_tests", "runtime_dependencies")


def _load(name: str) -> dict[str, Any]:
    return json.loads((ROOT / "bench" / name).read_text())


def load_optional(name: str) -> dict[str, Any] | None:
    path = ROOT / "bench" / name
    return json.loads(path.read_text()) if path.exists() else None


def real_calibration_row(real: dict[str, Any] | None) -> tuple[str, str, str]:
    """The real-model row, from bench/calibration-real.json written by the CI calibration job."""
    label = "Calibration error (ECE), real model"
    if real is None:
        return (
            label,
            "not measured yet",
            "CI runs `make calibrate-real` when the `OPENAI_API_KEY` secret is set",
        )
    failed = f", {real['failures']} failed" if real["failures"] else ""
    return (
        label,
        f"{real['ece']} ({real['model']}, {real['method']})",
        f"`make calibrate-real` in CI on the same {real['items']} labelled reviews{failed}; "
        f"MCE {real['max_calibration_error']}, Brier {real['brier']}, accuracy "
        f"{real['accuracy']}; {real['requests']} requests; commit `{real['commit']}`, "
        f"{real['date']}",
    )


def render(stats: dict[str, Any], bench: dict[str, Any], real: dict[str, Any] | None = None) -> str:
    t = stats["tests"]
    lp, sp = bench["paths"]["logprobs"], bench["paths"]["sampling"]
    cal = bench["calibration"]
    m = bench["machine"]
    where = (
        f"{m['cpus']} CPU {m['processor']}, Python {m['python']}, "
        f"commit `{bench['commit']}`, {bench['date']}"
    )
    runs = f"{bench['settings']['runs']} runs after {bench['settings']['warmup']} warm-up"
    delay = bench["settings"]["fake_delay_ms"]
    lu, su = lp["usage_per_decision"], sp["usage_per_decision"]
    src = sum(stats["loc_source"].values())
    tst = sum(stats["loc_tests"].values())
    rows = [
        ("Source code", f"{src} lines of Python", "`scc src`, code lines only"),
        ("Test code", f"{tst} lines of Python", "`scc tests`, code lines only"),
        (
            "Tests",
            f"{t['count']} tests, {t['line_coverage_pct']}% line coverage, {t['wall_time_s']} s",
            "`pytest --cov=llm_decide`, wall time of the whole suite",
        ),
        (
            "Runtime dependencies",
            f"{len(stats['runtime_dependencies'])} ({', '.join(stats['runtime_dependencies'])})",
            "`[project.dependencies]`; `openai` and `anthropic` are optional extras",
        ),
        ("Wheel size", f"{stats['wheel_kb']} KB", "`uv build --wheel`"),
        (
            "Overhead per decision, log-probabilities",
            f"p50 {lp['overhead_ms_p50']} ms, p95 {lp['overhead_ms_p95']} ms",
            f"fake provider with a fixed {delay:g} ms delay, delay subtracted; {runs}; {where}",
        ),
        (
            "Overhead per decision, sampling (n=20)",
            f"p50 {sp['overhead_ms_p50']} ms, p95 {sp['overhead_ms_p95']} ms",
            f"same setup, 20 concurrent samples; {runs}",
        ),
        (
            "Cost per decision",
            f"log-probabilities: {lu['requests']} request, {lu['input_tokens']} in / "
            f"{lu['output_tokens']} out tokens; sampling: {su['requests']} requests, "
            f"{su['input_tokens']} in / {su['output_tokens']} out tokens",
            "fake provider usage (tokens estimated as characters / 4) for one review question",
        ),
        (
            "Calibration error (ECE)",
            f"log-probabilities {cal['ece_logprobs']}, sampling n=20 {cal['ece_sampling_mean']}",
            f"{cal['fixture_items']} labelled reviews with scripted (not real) model "
            "distributions; sampling is the mean over 10 seeds",
        ),
        real_calibration_row(real),
    ]
    lines = ["| Metric | Value | How it was measured |", "|---|---|---|"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    return "\n".join(lines)


def splice(readme: str, table: str) -> str:
    head, rest = readme.split(START, 1)
    _, tail = rest.split(END, 1)
    return f"{head}{START}\n{table}\n{END}{tail}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--fresh", help="stats.json from a fresh run to compare against")
    args = parser.parse_args()
    stats = _load("stats.json")
    readme_path = ROOT / "README.md"
    readme = readme_path.read_text()
    updated = splice(
        readme, render(stats, _load("results.json"), load_optional("calibration-real.json"))
    )
    if not args.check:
        readme_path.write_text(updated)
        return 0
    ok = True
    if updated != readme:
        print("README 'By the numbers' is out of date: run `make stats`", file=sys.stderr)
        ok = False
    if args.fresh:
        fresh = json.loads(Path(args.fresh).read_text())
        fresh_tests, committed_tests = fresh["tests"]["count"], stats["tests"]["count"]
        drift = [k for k in DETERMINISTIC if fresh[k] != stats[k]]
        if fresh_tests != committed_tests:
            drift.append("tests.count")
        if drift:
            print(
                f"bench/stats.json is stale ({', '.join(drift)}): run `make stats`", file=sys.stderr
            )
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
