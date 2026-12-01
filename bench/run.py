"""Benchmark: library overhead per decision, cost per decision, calibration error by path.

Rules (STANDARDS 4.13): warm-up, at least 30 measured runs, monotonic clock, and a fake
provider with a known fixed delay so the library's own overhead is measured separately
from the provider. Raw timings are written next to the summary.

    uv run python bench/run.py            # writes bench/results.json
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import statistics
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from llm_decide import DecideOptions, Decider, FakeProvider, YesNo, calibrate
from llm_decide.adapters.files import load_fixtures, load_question_set

ROOT = Path(__file__).resolve().parent.parent
WARMUP = 5
RUNS = 50
DELAY_S = 0.010
SAMPLES = 20
SAMPLING_SEEDS = range(10)
QUESTION = YesNo(id="pos", text="Does this review express an overall positive opinion?")
Method = Literal["logprobs", "sampling"]
SUBJECT = "Sturdy, quiet, and easy to clean. Would buy again."


def _percentile(values: list[float], q: int) -> float:
    return statistics.quantiles(values, n=100, method="inclusive")[q - 1]


async def _time_path(method: Method) -> list[float]:
    # concurrency = samples, so the sampling path waits for exactly one provider delay
    options = DecideOptions(method=method, samples=SAMPLES, concurrency=SAMPLES, seed=0)
    decider = Decider(FakeProvider(delay_s=DELAY_S), "fake-1", options)
    overheads: list[float] = []
    for i in range(WARMUP + RUNS):
        start = time.perf_counter_ns()
        outcome = await decider.decide(QUESTION, SUBJECT)
        elapsed_ms = (time.perf_counter_ns() - start) / 1e6
        assert outcome.ok, outcome
        if i >= WARMUP:
            overheads.append(elapsed_ms - DELAY_S * 1000)
    return overheads


async def _usage(method: Method) -> dict[str, float]:
    options = DecideOptions(method=method, samples=SAMPLES, seed=0)
    outcome = await Decider(FakeProvider(), "fake-1", options).decide(QUESTION, SUBJECT)
    u = outcome.usage
    return {
        "requests": u.requests,
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
    }


async def _ece(method: Method, seed: int | None) -> float:
    qs = load_question_set(ROOT / "questions/reviews.toml")
    fixtures = load_fixtures(ROOT / "fixtures/calibration.jsonl")
    script = {f.subject: f.scripted for f in fixtures if f.scripted}
    options = DecideOptions(method=method, samples=SAMPLES, seed=seed)
    run = await calibrate(Decider(FakeProvider(script), "fake-1", options), qs, fixtures, "fake-1")
    return run.summary.ece


def _commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


async def main() -> None:
    paths: dict[str, dict[str, object]] = {}
    summary: dict[str, object] = {}
    methods: tuple[Method, ...] = ("logprobs", "sampling")
    for method in methods:
        raw = await _time_path(method)
        summary[method] = {
            "overhead_ms_p50": round(statistics.median(raw), 3),
            "overhead_ms_p95": round(_percentile(raw, 95), 3),
        }
        paths[method] = {
            "overhead_ms_p50": round(statistics.median(raw), 3),
            "overhead_ms_p95": round(_percentile(raw, 95), 3),
            "runs": len(raw),
            "usage_per_decision": await _usage(method),
            "raw_overhead_ms": [round(v, 4) for v in raw],
        }
    sampling_eces = [await _ece("sampling", s) for s in SAMPLING_SEEDS]
    result = {
        "machine": {
            "platform": platform.platform(),
            "processor": platform.machine(),
            "cpus": os.cpu_count(),
            "python": platform.python_version(),
        },
        "commit": _commit(),
        "date": datetime.now(UTC).date().isoformat(),
        "settings": {
            "warmup": WARMUP,
            "runs": RUNS,
            "fake_delay_ms": DELAY_S * 1000,
            "samples": SAMPLES,
            "clock": "time.perf_counter_ns",
        },
        "paths": paths,
        "calibration": {
            "fixture_items": len(load_fixtures(ROOT / "fixtures/calibration.jsonl")),
            "ece_logprobs": round(await _ece("logprobs", None), 4),
            "ece_sampling_mean": round(statistics.mean(sampling_eces), 4),
            "ece_sampling_seeds": [round(v, 4) for v in sampling_eces],
        },
    }
    out = ROOT / "bench/results.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    summary["calibration"] = result["calibration"]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
