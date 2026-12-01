"""End-to-end happy path through the CLI with the fake provider."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from llm_decide.cli import main


@pytest.fixture
def workdir(tmp_path: Path, root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    shutil.copytree(root / "questions", tmp_path / "questions")
    shutil.copytree(root / "fixtures", tmp_path / "fixtures")
    monkeypatch.chdir(tmp_path)
    for var in ("LLM_DECIDE_PROVIDER", "LLM_DECIDE_MODEL", "LLM_DECIDE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    return tmp_path


def test_ask_prints_probabilities(workdir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        ["ask", "Broke in a day.", "--set", "questions/reviews.toml", "--question", "positive"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "%" in out
    assert "log-probabilities" in out
    assert "reviews@1.0.0" in out


def test_ask_json_sampling(workdir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["ask", "x", "--scale", "Useful?", "--method", "sampling", "--seed", "1", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert code == 0
    assert data["distribution"]["samples"] == 20
    assert set(data["distribution"]["intervals"]) == {"1", "2", "3", "4", "5"}


def test_calibrate_writes_html_and_json(workdir: Path) -> None:
    code = main(
        [
            "calibrate",
            "fixtures/calibration.jsonl",
            "--set",
            "questions/reviews.toml",
            "--out",
            "out/report.html",
            "--json",
            "out/run.json",
        ]
    )
    assert code == 0
    assert "Reliability curve" in (workdir / "out/report.html").read_text()
    assert json.loads((workdir / "out/run.json").read_text())["summary"]["items"] == 40


def test_lock_check_fails_on_drift(workdir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["lock", "--check", "questions/reviews.toml"]) == 0
    path = workdir / "questions/reviews.toml"
    path.write_text(path.read_text().replace("overall positive", "positive"))
    assert main(["lock", "--check", "questions/reviews.toml"]) == 2
    assert "Bump the version" in capsys.readouterr().err


def test_fake_script_scripts_the_fake(
    workdir: Path, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = root / "demo/fake-script.json"
    code = main(
        ["ask", "Stopped working.", "--yes-no", "Positive?", "--fake-script", str(script), "--json"]
    )
    data = json.loads(capsys.readouterr().out)
    assert code == 0
    assert data["distribution"]["probabilities"]["no"] == pytest.approx(0.96)


def test_calibrate_with_fake_script_keeps_fixture_answers(workdir: Path, root: Path) -> None:
    script = str(root / "demo/fake-script.json")
    args = ["calibrate", "fixtures/calibration.jsonl", "--set", "questions/reviews.toml"]
    assert main([*args, "--fake-script", script, "--json", "out/run.json"]) == 0
    assert json.loads((workdir / "out/run.json").read_text())["failures"] == []
