from __future__ import annotations

import re
from pathlib import Path

import pytest

from llm_decide import Decider, FakeProvider, QuestionSetDriftError, calibrate
from llm_decide.adapters.files import (
    load_fixtures,
    load_lock,
    load_question_set,
    load_verified,
    resolve_set,
    save_lock,
)
from llm_decide.adapters.html_report import Chrome, render_comparison, render_report
from llm_decide.application.compare import compare


def test_committed_question_sets_match_the_lock(root: Path) -> None:
    lock = load_lock(root / "questions/questions.lock.json")
    for path in sorted((root / "questions").rglob("*.toml")):
        qs = load_question_set(path)
        assert lock.sets.get(qs.key) == qs.fingerprint, f"{path.name}: run `make lock`"


def test_drifted_set_is_refused(tmp_path: Path, root: Path) -> None:
    original = (root / "questions/reviews.toml").read_text()
    path = tmp_path / "reviews.toml"
    path.write_text(original)
    lock_path = tmp_path / "lock.json"
    save_lock(load_lock(lock_path).with_set(load_question_set(path)), lock_path)
    path.write_text(original.replace("overall positive", "positive"))
    with pytest.raises(QuestionSetDriftError):
        load_verified(path, lock_path)


async def test_calibration_report_is_self_contained_html(root: Path) -> None:
    qs = load_question_set(root / "questions/reviews.toml")
    fixtures = load_fixtures(root / "fixtures/calibration.jsonl")
    script = {f.subject: f.scripted for f in fixtures if f.scripted}
    run = await calibrate(Decider(FakeProvider(script), "fake-1"), qs, fixtures, "fake-1")
    assert run.summary.items == len(fixtures) == 40
    assert run.failures == ()
    html = render_report(run)
    assert html.startswith("<!doctype html>")
    assert "<svg" in html
    assert "<polyline" in html
    assert "<script" not in html
    assert "http" not in html.split("<body>")[1]


async def test_report_has_no_colour_with_a_hue_and_takes_site_chrome(root: Path) -> None:
    qs = load_question_set(root / "questions/reviews.toml")
    fixtures = load_fixtures(root / "fixtures/calibration.jsonl")[:5]
    script = {f.subject: f.scripted for f in fixtures if f.scripted}
    run = await calibrate(Decider(FakeProvider(script), "fake-1"), qs, fixtures, "fake-1")
    standalone = render_report(run)
    for colour in re.findall(r"#([0-9a-fA-F]{6})\b", standalone):
        r, g, b = colour[0:2], colour[2:4], colour[4:6]
        assert r == g == b, f"#{colour} has a hue"
    chrome = Chrome(
        head='<link rel="stylesheet" href="/ink.css">',
        header="<header>H</header>",
        footer="<footer>F</footer>",
    )
    site = render_report(run, chrome=chrome)
    assert '<link rel="stylesheet" href="/ink.css">' in site
    assert "<header>H</header>" in site
    assert "<footer>F</footer>" in site
    assert "--page:#0a0a0a" not in site  # tokens come from the site's stylesheet


def test_resolve_set_takes_a_path_or_finds_name_at_version(root: Path) -> None:
    questions = root / "questions"
    assert resolve_set("x/any.toml", questions) == Path("x/any.toml")
    assert resolve_set("reviews@1.0.0", questions) == questions / "reviews.toml"
    assert resolve_set("reviews@1.1.0", questions).name == "reviews-1.1.0.toml"
    with pytest.raises(ValueError, match=r"no question set reviews@9\.9\.9"):
        resolve_set("reviews@9.9.9", questions)
    with pytest.raises(ValueError, match="neither"):
        resolve_set("reviews", questions)


async def test_comparison_report_shows_agreement_kappa_and_disagreements(root: Path) -> None:
    old = load_question_set(root / "questions/reviews.toml")
    new = load_question_set(resolve_set("reviews@1.1.0", root / "questions"))
    fixtures = load_fixtures(root / "fixtures/calibration.jsonl")
    run = await compare(Decider(FakeProvider(), "fake-1"), old, new, fixtures, "fake-1")
    html = render_comparison(run)
    assert html.startswith("<!doctype html>")
    assert "Cohen&#x27;s kappa" in html
    assert f"{run.overall.agreement:.1%}" in html
    assert "reviews@1.0.0 against reviews@1.1.0" in html
    assert all(f"<td>{p.item_id}</td>" in html for p in run.disagreements)
    assert "<script" not in html
    for colour in re.findall(r"#([0-9a-fA-F]{6})\b", html):
        assert colour[0:2] == colour[2:4] == colour[4:6], f"#{colour} has a hue"
