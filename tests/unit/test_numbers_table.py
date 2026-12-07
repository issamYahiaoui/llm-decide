"""The README numbers table states the real-model run only when one was recorded."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from numbers_table import real_calibration_row  # noqa: E402

RECORD: dict[str, Any] = {
    "provider": "openai",
    "model": "gpt-x",
    "method": "logprobs",
    "question_set": "reviews@1.0.0",
    "items": 40,
    "failures": 0,
    "ece": 0.0712,
    "max_calibration_error": 0.2,
    "brier": 0.31,
    "accuracy": 0.85,
    "requests": 40,
    "input_tokens": 2800,
    "output_tokens": 40,
    "date": "2026-12-07",
    "commit": "abc1234",
}


def test_without_a_run_the_row_says_it_was_not_measured() -> None:
    label, value, how = real_calibration_row(None)
    assert label == "Calibration error (ECE), real model"
    assert value == "not measured yet"
    assert "OPENAI_API_KEY" in how


def test_a_recorded_run_states_model_date_commit_and_ece() -> None:
    _, value, how = real_calibration_row(RECORD)
    assert value == "0.0712 (gpt-x, logprobs)"
    assert "2026-12-07" in how
    assert "`abc1234`" in how
    assert "failed" not in how


def test_failed_items_are_stated() -> None:
    _, _, how = real_calibration_row({**RECORD, "failures": 3, "items": 37})
    assert "37 labelled reviews, 3 failed" in how
