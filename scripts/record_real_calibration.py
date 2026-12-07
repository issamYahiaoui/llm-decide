"""Record a real-model calibration run as the summary the README's numbers table reads.

uv run python scripts/record_real_calibration.py build/calibration-real.json
    # writes bench/calibration-real.json, then regenerate the table with numbers_table.py

The input is the `--json` output of `llm-decide calibrate`. Only aggregate numbers are kept:
no subjects, prompts or answers.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from llm_decide.adapters.vcs import current_commit
from llm_decide.application.calibrate import CalibrationRun

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "bench" / "calibration-real.json"


class RealCalibration(BaseModel):
    """What the README states about the latest real-model calibration run."""

    model_config = ConfigDict(frozen=True)

    provider: str
    model: str
    method: str
    question_set: str
    items: int
    failures: int
    ece: float
    max_calibration_error: float
    brier: float
    accuracy: float
    requests: int
    input_tokens: int
    output_tokens: int
    date: str
    commit: str | None


def summarise_run(
    run: CalibrationRun, provider: str, date: str, commit: str | None
) -> RealCalibration:
    s = run.summary
    return RealCalibration(
        provider=provider,
        model=run.model,
        method=run.method,
        question_set=run.question_set,
        items=s.items,
        failures=len(run.failures),
        ece=round(s.ece, 4),
        max_calibration_error=round(s.max_calibration_error, 4),
        brier=round(s.brier, 4),
        accuracy=round(s.accuracy, 4),
        requests=run.usage.requests,
        input_tokens=run.usage.input_tokens,
        output_tokens=run.usage.output_tokens,
        date=date,
        commit=commit[:7] if commit else None,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="JSON written by `llm-decide calibrate --json`")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--provider", default=os.environ.get("LLM_DECIDE_PROVIDER", "openai"))
    args = parser.parse_args()
    run = CalibrationRun.model_validate_json(Path(args.run).read_text())
    if run.summary.items == 0:
        raise SystemExit("the run has no predictions; nothing to record")
    date = datetime.now(UTC).date().isoformat()
    record = summarise_run(run, args.provider, date, current_commit())
    out = Path(args.out)
    out.write_text(json.dumps(record.model_dump(mode="json"), indent=2) + "\n")
    print(f"recorded {record.model} ECE {record.ece} on {record.items} items: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
