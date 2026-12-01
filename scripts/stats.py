"""Measure size, tests, coverage, dependencies and wheel size into bench/stats.json.

uv run python scripts/stats.py              # needs `scc` on PATH (go install)
uv run python scripts/stats.py --out x.json # write elsewhere (CI drift check)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str]) -> str:
    return subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True).stdout


def lines_of_code(path: str) -> dict[str, int]:
    scc = shutil.which("scc") or str(Path.home() / "go/bin/scc")
    data: list[dict[str, object]] = json.loads(_run([scc, "--format", "json", "--no-cocomo", path]))
    return {str(row["Name"]): int(str(row["Code"])) for row in data}


def test_stats(tmp: Path) -> dict[str, float]:
    junit = tmp / "junit.xml"
    cov = tmp / "coverage.json"
    start = time.perf_counter()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            f"--junitxml={junit}",
            "--cov=llm_decide",
            f"--cov-report=json:{cov}",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    wall = time.perf_counter() - start
    suite = ET.parse(junit).getroot().find("testsuite")
    assert suite is not None
    covered = json.loads(cov.read_text())["totals"]["percent_covered"]
    return {
        "count": int(suite.get("tests", "0")),
        "line_coverage_pct": round(float(covered), 1),
        "wall_time_s": round(wall, 2),
    }


def wheel_kb(tmp: Path) -> float:
    _run(["uv", "build", "--wheel", "--out-dir", str(tmp / "dist")])
    (wheel,) = (tmp / "dist").glob("*.whl")
    return round(wheel.stat().st_size / 1024, 1)


def runtime_dependencies() -> list[str]:
    with (ROOT / "pyproject.toml").open("rb") as fh:
        return list(tomllib.load(fh)["project"]["dependencies"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "bench/stats.json"))
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        stats = {
            "loc_source": lines_of_code("src"),
            "loc_tests": lines_of_code("tests"),
            "tests": test_stats(Path(tmp)),
            "runtime_dependencies": runtime_dependencies(),
            "wheel_kb": wheel_kb(Path(tmp)),
        }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
