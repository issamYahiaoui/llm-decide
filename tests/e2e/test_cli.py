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
    for var in (
        "LLM_DECIDE_PROVIDER",
        "LLM_DECIDE_MODEL",
        "LLM_DECIDE_API_KEY",
        "LLM_DECIDE_CACHE_DIR",
    ):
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


CALIBRATE = ["calibrate", "fixtures/calibration.jsonl", "--set", "questions/reviews.toml"]


def test_fit_temperature_reports_and_stores_it(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--fit-temperature", "--temperatures", "out/t.json", "--out", "out/report.html"]
    assert main([*CALIBRATE, *args]) == 0
    out = capsys.readouterr().out
    assert "temperature 1.568" in out
    assert "ECE    0.059 -> 0.064" in out
    assert "Temperature scaling" in (workdir / "out/report.html").read_text()
    stored = json.loads((workdir / "out/t.json").read_text())["sets"]["reviews@1.0.0"]["fake-1"]
    assert stored["temperature"] == pytest.approx(1.5675, abs=1e-4)
    assert stored["items"] == 40


def test_committed_temperature_matches_a_fresh_fit(workdir: Path, root: Path) -> None:
    assert main([*CALIBRATE, "--fit-temperature", "--temperatures", "out/t.json"]) == 0
    fresh = json.loads((workdir / "out/t.json").read_text())
    committed = json.loads((root / "questions/temperatures.json").read_text())
    assert committed.keys() == fresh.keys()
    for key, models in fresh["sets"].items():
        for model, values in models.items():
            stored = committed["sets"][key][model]
            assert stored.keys() == values.keys()
            for field, value in values.items():
                expected = pytest.approx(value, rel=1e-9) if isinstance(value, float) else value
                assert stored[field] == expected, f"{key} {model} {field}: run `make temperature`"


def test_ask_calibrated_applies_the_stored_temperature(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ask = ["ask", "Sturdy, quiet.", "--set", "questions/reviews.toml", "--question", "positive"]
    assert main([*ask, "--json"]) == 0
    raw = json.loads(capsys.readouterr().out)["distribution"]["probabilities"]["no"]
    assert main([*ask, "--json", "--calibrated"]) == 0
    calibrated = json.loads(capsys.readouterr().out)["distribution"]["probabilities"]["no"]
    assert 0.5 < calibrated < raw  # a temperature above 1 softens, the answer stays "no"


def test_ask_calibrated_without_a_fit_fails_before_calling(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ask = ["ask", "x", "--set", "questions/reviews.toml", "--question", "positive"]
    assert main([*ask, "--calibrated", "--model", "unfitted"]) == 2
    assert "no fitted temperature" in capsys.readouterr().err


def test_ask_scores_full_labels(workdir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = {
        "charged twice": {
            "label_logprobs": {"billing dispute": -0.4, "billing question": -2.0, "other": -5.0}
        }
    }
    (workdir / "script.json").write_text(json.dumps(script))
    args = ["ask", "I was charged twice.", "--one-of", "Topic?"]
    args += ["--options", "billing dispute,billing question,other"]
    code = main([*args, "--method", "likelihood", "--fake-script", "script.json"])
    out = capsys.readouterr().out
    assert code == 0
    assert "→ billing dispute" in out
    assert "label likelihood" in out


def _requests(path: Path) -> int:
    return json.loads(path.read_text())["usage"]["requests"]


def test_cached_calibration_makes_no_requests_until_the_version_changes(workdir: Path) -> None:
    cached = [*CALIBRATE, "--cache", "out/cache"]
    assert main([*cached, "--json", "out/first.json"]) == 0
    assert main([*cached, "--json", "out/second.json"]) == 0
    first = json.loads((workdir / "out/first.json").read_text())
    second = json.loads((workdir / "out/second.json").read_text())
    assert first["usage"]["requests"] == 40
    assert second["usage"]["requests"] == 0
    assert second["summary"] == first["summary"]

    path = workdir / "questions/reviews.toml"
    path.write_text(path.read_text().replace('version = "1.0.0"', 'version = "1.0.1"'))
    assert main([*cached, "--json", "out/bumped.json"]) == 0
    assert _requests(workdir / "out/bumped.json") == 40


def test_ask_from_cache_says_so(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LLM_DECIDE_CACHE_DIR", str(workdir / "cache"))
    ask = ["ask", "Broke in a day.", "--yes-no", "Positive?"]
    assert main(ask) == 0
    assert "from cache" not in capsys.readouterr().out
    assert main(ask) == 0
    assert "0 request(s)" in (out := capsys.readouterr().out)
    assert "from cache" in out
    assert main([*ask, "--no-cache"]) == 0
    assert "from cache" not in capsys.readouterr().out


def test_calibrate_stops_sending_once_the_budget_is_spent(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["calibrate", "fixtures/calibration.jsonl", "--set", "questions/reviews.toml"]
    budget = ["--budget-tokens", "1", "--concurrency", "1", "--progress"]
    code = main([*args, *budget, "--json", "out/run.json"])
    captured = capsys.readouterr()
    assert code == 1
    assert "items 1 " in captured.out
    assert "39 not sent: the token budget was spent" in captured.out
    lines = captured.err.splitlines()
    assert len(lines) == 40
    assert lines[0].startswith("decided 1/40 · 0 failed · 0 cached · ")
    assert lines[-1].startswith("decided 40/40 · 39 failed · 0 cached · ")
    assert lines[-1].endswith(" tokens of 1")
    run = json.loads((workdir / "out/run.json").read_text())
    assert {f["kind"] for f in run["failures"]} == {"budget_exceeded"}
    assert run["usage"]["requests"] == 1


def test_compare_prints_agreement_and_kappa_and_writes_the_report(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["compare", "reviews@1.0.0", "reviews@1.1.0", "fixtures/calibration.jsonl"]
    code = main([*args, "--out", "out/compare.html", "--json", "out/compare.json"])
    out = capsys.readouterr().out
    data = json.loads((workdir / "out/compare.json").read_text())
    assert code == 0
    assert "agreement" in out
    assert "Cohen's kappa" in out
    assert data["overall"]["items"] == 40
    assert f"{data['overall']['agreement']:.1%}" in out
    html = (workdir / "out/compare.html").read_text()
    assert "Judge agreement" in html
    assert f"{data['overall']['kappa']:.3f}" in html


def test_compare_same_version_agrees_fully(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sets = ["questions/reviews.toml", "reviews@1.0.0"]
    assert main(["compare", *sets, "fixtures/calibration.jsonl"]) == 0
    assert "agreement 100.0% on 40 items" in capsys.readouterr().out


def test_compare_unknown_version_is_a_readable_error(
    workdir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["compare", "reviews@1.0.0", "reviews@2.0.0", "fixtures/calibration.jsonl"]
    assert main(args) == 2
    assert "no question set reviews@2.0.0" in capsys.readouterr().err
