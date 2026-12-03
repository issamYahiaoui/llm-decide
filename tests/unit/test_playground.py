"""The browser playground's bridge, run here under CPython against the same library code."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "site/playground"))

from verdict_playground import decide, parse_samples, run  # noqa: E402

PRESETS: list[dict[str, Any]] = json.loads((ROOT / "site/playground/presets.json").read_text())


def _preset(preset_id: str) -> dict[str, Any]:
    return next(p["input"] for p in PRESETS if p["id"] == preset_id)


@pytest.mark.parametrize("preset", PRESETS, ids=[p["id"] for p in PRESETS])
async def test_each_preset_gives_its_stated_result(preset: dict[str, Any]) -> None:
    result = await decide(preset["input"])
    expect = preset["expect"]
    assert result["verdict"]["state"] == expect["state"]
    assert result["verdict"]["answer"] == expect["answer"]
    assert result["outcome"]["distribution"]["method"] == expect["method"]


async def test_logprob_preset_numbers() -> None:
    result = await decide(_preset("logprobs"))
    dist = result["outcome"]["distribution"]
    assert dist["probabilities"]["no"] == pytest.approx(0.9797, abs=1e-3)
    assert dist["coverage"] == pytest.approx(0.9987, abs=1e-3)
    assert result["outcome"]["usage"]["requests"] == 1


async def test_sampling_reports_intervals_and_coverage() -> None:
    result = await decide(_preset("sampling"))
    dist = result["outcome"]["distribution"]
    assert dist["samples"] == 19
    assert dist["coverage"] == pytest.approx(19 / 20)
    assert dist["probabilities"]["B"] == pytest.approx(11 / 19)
    assert 0 < dist["intervals"]["B"]["low"] < 11 / 19 < dist["intervals"]["B"]["high"] < 1
    assert result["outcome"]["usage"]["requests"] == 20


async def test_lowering_the_threshold_turns_abstain_into_answer() -> None:
    result = await decide({**_preset("sampling"), "threshold": 0.5})
    assert result["verdict"]["state"] == "answer"
    assert result["verdict"]["label"] == "neutral"


async def test_forcing_logprobs_without_a_valid_token_is_a_typed_failure() -> None:
    result = await decide({**_preset("fallback"), "method": "logprobs"})
    assert result["verdict"] == {
        "state": "failure",
        "kind": "no_valid_answer",
        "message": "no log-probabilities on a valid answer key in the response",
    }


async def test_sampling_with_nothing_recorded_fails_instead_of_inventing_answers() -> None:
    result = await decide({**_preset("logprobs"), "method": "sampling"})
    assert result["verdict"]["state"] == "failure"
    assert result["verdict"]["kind"] == "provider_error"
    assert "no sampled answers recorded" in result["verdict"]["message"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"logprobs": "{ nope"}, "Log-probabilities: not valid JSON"),
        ({"logprobs": '{"yes": 0.5}'}, "is above 0"),
        ({"logprobs": "[1, 2]"}, "Log-probabilities:"),
        ({"threshold": 2}, "threshold"),
        ({"question": {"kind": "one_of", "text": "Pick", "options": ["a", " "]}}, "options"),
        ({"question": {"kind": "scale", "text": "Rate", "low": 5, "high": 3}}, "high must be"),
        ({"question": {"kind": "yes_no", "text": ""}}, "question.text"),
        ({"samples": "2000 x yes"}, "at most 1000"),
        ({"subject": "x" * 5000}, "subject"),
    ],
)
async def test_bad_input_gives_a_readable_error(change: dict[str, Any], message: str) -> None:
    result = await decide({**_preset("logprobs"), **change})
    assert message in result["error"]


def test_counted_sample_lines() -> None:
    assert parse_samples("2 x yes\n\n1 \u00d7 no\nmaybe\n3*B") == (
        "yes",
        "yes",
        "no",
        "maybe",
        "B",
        "B",
        "B",
    )


async def test_run_is_json_in_json_out() -> None:
    out = json.loads(await run(json.dumps(_preset("scale"))))
    assert out["verdict"]["label"] == "4"
    assert out["keys"] == {k: k for k in "12345"}
    assert out["prompt"][0]["role"] == "system"
