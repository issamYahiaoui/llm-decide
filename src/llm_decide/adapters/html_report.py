"""Self-contained HTML reports: calibration (with a reliability curve) and judge agreement."""

from __future__ import annotations

from html import escape

from pydantic import BaseModel, ConfigDict

from llm_decide.application.calibrate import CalibrationRun
from llm_decide.application.compare import ComparisonRun
from llm_decide.domain.agreement import Agreement
from llm_decide.domain.calibration import Bin

_SIZE = 320
_PAD = 40
_LEFT = 60  # room for the y tick labels and the rotated axis title

# Black, white and grey only. A standalone report carries its own tokens (dark by default,
# `<html data-theme="light">` for light); on the site the shared stylesheet provides them.
_TOKENS = """
:root { --page:#0a0a0a; --fill:#141414; --fill-2:#212121; --line:#2e2e2e; --line-strong:#757575;
        --ink:#f5f5f5; --ink-secondary:#bdbdbd; --ink-meta:#9a9a9a;
        --font-display: system-ui, sans-serif; --font-sans: system-ui, sans-serif;
        --font-mono: ui-monospace, monospace; --radius-tile: 16px; }
[data-theme="light"] { --page:#ffffff; --fill:#f7f7f7; --fill-2:#eeeeee; --line:#e0e0e0;
        --line-strong:#858585; --ink:#111111; --ink-secondary:#454545; --ink-meta:#666666; }
* { box-sizing: border-box; }
body { margin:0; background:var(--page); color:var(--ink); font:400 16px/1.55 var(--font-sans); }
h1, h2, p, figure { margin: 0; } h1, h2 { font-family: var(--font-display); font-weight: 500; }
h1 { font-size: 40px; line-height: 1.1; } h2 { font-size: 28px; line-height: 1.15; }
.wrap { max-width: 1200px; margin: 0 auto; padding-inline: 16px; }
.page { padding-block: 60px; }
.meta { color: var(--ink-meta); font-size: 13px; }
.state { display:inline-flex; align-items:center; gap:8px; font-weight:500; }
.state::before { content:""; width:10px; height:10px; border:2px solid var(--ink);
        border-radius:50%; }
.state.ok::before { background: var(--ink); }
.state.fail::before { border-radius: 0; transform: rotate(45deg); }
.block { overflow: hidden; border: 1px solid var(--line); border-radius: var(--radius-tile); }
.block > figcaption { padding: 12px 16px; border-bottom: 1px solid var(--line);
        background: var(--fill);
        color: var(--ink-secondary); font: 400 13px/1.4 var(--font-mono); }
.scroll { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th, td { padding: 12px 16px; border-bottom: 1px solid var(--line); text-align: start; }
th { color: var(--ink-meta); font-size: 13px; font-weight: 500; }
tbody tr:last-child > * { border-bottom: 0; }
td.num, th.num { text-align: end; font: 400 13px var(--font-mono);
        font-variant-numeric: tabular-nums; }
th.num { font-family: inherit; }
"""

# Report layout, built only on the tokens above (or the site's identical ones).
_CSS = """
.report > * + * { margin-block-start: 12px; }
.report > .section { margin-block-start: 88px; }
.report .section > h2 + * { margin-block-start: 12px; }
.report .section > h2 + .intro + * { margin-block-start: 24px; }
.report .section > .block + .chart { margin-block-start: 24px; }
.report .intro { max-width: 60ch; color: var(--ink-secondary); }
.report .meta { overflow-wrap: anywhere; }
.tiles { display:grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap:16px; }
.report > .tiles { margin-block-start: 24px; }
.tile { display:grid; gap:4px; padding:16px; border:1px solid var(--line);
        border-radius:var(--radius-tile); }
.tile b { font: 500 28px/1.1 var(--font-display); font-variant-numeric: tabular-nums; }
.tile span { color: var(--ink-meta); font-size: 13px; }
.chart { padding: 16px; border:1px solid var(--line); border-radius: var(--radius-tile);
        max-width: 480px; }
.chart svg { display:block; width:100%; height:auto; }
.chart text { fill: var(--ink-meta); font: 11px var(--font-sans); }
.chart .grid { stroke: var(--line); }
.chart .ideal { stroke: var(--line-strong); stroke-dasharray: 4 4; }
.chart .curve { fill: none; stroke: var(--ink); stroke-width: 2; }
.chart .point { fill: var(--ink); stroke: var(--page); stroke-width: 1.5; }
"""


def _x(v: float) -> float:
    return _LEFT + v * (_SIZE - _LEFT - _PAD)


def _y(v: float) -> float:
    return _SIZE - _PAD - v * (_SIZE - 2 * _PAD)


def reliability_svg(bins: tuple[Bin, ...]) -> str:
    parts = [
        f'<svg viewBox="0 0 {_SIZE} {_SIZE}" role="img" '
        'aria-label="Reliability curve: observed accuracy against stated confidence">'
    ]
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        parts.append(
            f'<line class="grid" x1="{_x(0)}" y1="{_y(t)}" x2="{_x(1)}" y2="{_y(t)}"/>'
            f'<text x="{_x(0) - 6}" y="{_y(t) + 4}" text-anchor="end">{t:.2f}</text>'
            f'<text x="{_x(t)}" y="{_SIZE - _PAD + 16}" text-anchor="middle">{t:.2f}</text>'
        )
    parts.append(f'<line class="ideal" x1="{_x(0)}" y1="{_y(0)}" x2="{_x(1)}" y2="{_y(1)}"/>')
    filled = [
        b for b in bins if b.count and b.mean_confidence is not None and b.accuracy is not None
    ]
    points = " ".join(f"{_x(b.mean_confidence or 0):.1f},{_y(b.accuracy or 0):.1f}" for b in filled)
    if points:
        parts.append(f'<polyline class="curve" points="{points}"/>')
    largest = max((b.count for b in filled), default=1)
    for b in filled:
        r = 3 + 5 * (b.count / largest)
        parts.append(
            f'<circle cx="{_x(b.mean_confidence or 0):.1f}" cy="{_y(b.accuracy or 0):.1f}" '
            f'r="{r:.1f}" class="point"><title>{b.count} items, confidence '
            f"{b.mean_confidence:.2f}, accuracy {b.accuracy:.2f}</title></circle>"
        )
    parts.append(
        f'<text x="{_SIZE / 2}" y="{_SIZE - 6}" text-anchor="middle">stated confidence</text>'
        f'<text x="12" y="{_SIZE / 2}" text-anchor="middle" '
        f'transform="rotate(-90 12 {_SIZE / 2})">observed accuracy</text></svg>'
    )
    return "".join(parts)


def _tile(value: str, label: str) -> str:
    return f'<div class="tile"><b>{escape(value)}</b><span>{escape(label)}</span></div>'


class Chrome(BaseModel):
    """Page furniture for embedding the report in a site: extra <head> markup, header, footer."""

    model_config = ConfigDict(frozen=True)

    head: str
    header: str
    footer: str


def _num(value: float | None) -> str:
    return "" if value is None else f"{value:.3f}"


def _correct(ok: bool) -> str:
    return '<span class="state ok">yes</span>' if ok else '<span class="state fail">no</span>'


def _table(caption: str, head: list[tuple[str, str]], rows: str) -> str:
    th = "".join(f'<th class="{cls}">{escape(name)}</th>' for name, cls in head)
    return (
        f'<figure class="block"><figcaption>{escape(caption)}</figcaption><div class="scroll">'
        f'<table class="data"><thead><tr>{th}</tr></thead><tbody>{rows}</tbody></table>'
        "</div></figure>"
    )


def _temperature_section(run: CalibrationRun) -> str:
    if run.temperature is None:
        return ""
    t, before, after = run.temperature, run.summary, run.temperature.summary
    rows = "".join(
        f'<tr><td>{name}</td><td class="num">{a:.3f}</td><td class="num">{b:.3f}</td></tr>'
        for name, a, b in (
            ("expected calibration error", before.ece, after.ece),
            ("max calibration error", before.max_calibration_error, after.max_calibration_error),
            ("Brier score", before.brier, after.brier),
            ("negative log-likelihood", t.nll_before, t.nll_after),
        )
    )
    table = _table(
        f"temperature {t.temperature:.3f}",
        [("metric", ""), ("before", "num"), ("after", "num")],
        rows,
    )
    return (
        '<section class="section"><h2>Temperature scaling</h2><p class="intro">'
        f"One temperature, {t.temperature:.3f}, fitted to minimise the log-likelihood of the "
        f"labels. {'Above 1 it softens' if t.temperature > 1 else 'Below 1 it sharpens'} every "
        "probability; the predicted key and accuracy do not change. It was fitted on these "
        f"same {before.items} items, so the after column is in-sample.</p>{table}"
        f'<div class="chart">{reliability_svg(after.bins)}</div></section>'
    )


def _page(title: str, chrome: Chrome | None, body: str) -> str:
    """One HTML page: self-contained tokens by default, or inside a site's `chrome`."""
    head = chrome.head if chrome else f"<style>{_TOKENS}</style>"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{head}
<title>{escape(title)}</title><style>{_CSS}</style></head>
<body>{chrome.header if chrome else ""}
<main id="main" class="wrap page report">
<h1>{escape(title)}</h1>
{body}
</main>{chrome.footer if chrome else ""}</body></html>
"""


def render_report(
    run: CalibrationRun, title: str = "Calibration report", chrome: Chrome | None = None
) -> str:
    """The report as one HTML page: self-contained by default, or inside a site's `chrome`."""
    s = run.summary
    bins = "".join(
        f'<tr><td>{b.low:.1f} to {b.high:.1f}</td><td class="num">{b.count}</td>'
        f'<td class="num">{_num(b.mean_confidence)}</td>'
        f'<td class="num">{_num(b.accuracy)}</td></tr>'
        for b in s.bins
    )
    items = "".join(
        f"<tr><td>{escape(p.item_id)}</td><td>{escape(p.predicted)}</td>"
        f'<td class="num">{p.confidence:.3f}</td><td>{escape(p.label)}</td>'
        f"<td>{_correct(p.correct)}</td></tr>"
        for p in run.predictions
    )
    failures = "".join(
        f"<tr><td>{escape(f.ref.question_id)}</td><td>{escape(f.kind.value)}</td>"
        f"<td>{escape(f.message)}</td></tr>"
        for f in run.failures
    )
    failure_section = (
        '<section class="section"><h2>Failures</h2><p class="intro">Typed failures, returned '
        "instead of raised; they are left out of the scores.</p>"
        + _table("failures", [("item", ""), ("kind", ""), ("message", "")], failures)
        + "</section>"
        if failures
        else ""
    )
    bins_table = _table(
        "bins",
        [("confidence", ""), ("items", "num"), ("mean confidence", "num"), ("accuracy", "num")],
        bins,
    )
    items_table = _table(
        "items",
        [("item", ""), ("predicted", ""), ("confidence", "num"), ("label", ""), ("correct", "")],
        items,
    )
    return _page(
        title,
        chrome,
        f"""<p class="meta">{escape(run.question_set)} · {escape(run.fingerprint[:23])}… ·
model {escape(run.model)} · method {escape(run.method)}</p>
<div class="tiles">
{_tile(f"{s.ece:.3f}", "expected calibration error")}
{_tile(f"{s.max_calibration_error:.3f}", "max calibration error")}
{_tile(f"{s.brier:.3f}", "Brier score")}
{_tile(f"{s.accuracy:.1%}", f"accuracy on {s.items} items")}
{_tile(f"{run.usage.requests}", "provider requests")}
</div>
<section class="section"><h2>Reliability curve</h2>
<p class="intro">Points on the dashed diagonal are perfectly calibrated; below it, overconfident.
Point size is the number of items in the bin.</p>
<div class="chart">{reliability_svg(s.bins)}</div></section>
<section class="section"><h2>Bins</h2>
<p class="intro">Ten equal-width bins of stated confidence, with the observed accuracy in each.</p>
{bins_table}
</section>
<section class="section"><h2>Items</h2>
<p class="intro">Every labelled item: the predicted key, its probability and whether it matched.</p>
{items_table}
</section>
{_temperature_section(run)}
{failure_section}""",
    )


def _kappa(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _agreement_row(name: str, a: Agreement) -> str:
    return (
        f'<tr><td>{escape(name)}</td><td class="num">{a.items}</td>'
        f'<td class="num">{a.agreement:.1%}</td><td class="num">{_kappa(a.kappa)}</td>'
        f'<td class="num">{a.accuracy_a:.1%}</td><td class="num">{a.accuracy_b:.1%}</td></tr>'
    )


def render_comparison(
    run: ComparisonRun, title: str = "Judge agreement", chrome: Chrome | None = None
) -> str:
    """Agreement and Cohen's kappa between two question set versions, as one HTML page."""
    o = run.overall
    head = [
        ("question", ""),
        ("items", "num"),
        ("agreement", "num"),
        ("kappa", "num"),
        (f"accuracy {run.a.question_set}", "num"),
        (f"accuracy {run.b.question_set}", "num"),
    ]
    rows = "".join(_agreement_row(q.question_id, q.agreement) for q in run.questions)
    rows += _agreement_row("all questions", o)
    differ = "".join(
        f"<tr><td>{escape(p.item_id)}</td><td>{escape(p.question_id)}</td>"
        f'<td>{escape(p.a)}</td><td class="num">{p.confidence_a:.3f}</td>'
        f'<td>{escape(p.b)}</td><td class="num">{p.confidence_b:.3f}</td>'
        f"<td>{escape(p.label)}</td></tr>"
        for p in run.disagreements
    )
    differ_section = (
        '<section class="section"><h2>Disagreements</h2><p class="intro">Every item the two '
        "versions answered differently, with each answer's probability and the label.</p>"
        + _table(
            "disagreements",
            [
                ("item", ""),
                ("question", ""),
                (run.a.question_set, ""),
                ("confidence", "num"),
                (run.b.question_set, ""),
                ("confidence", "num"),
                ("label", ""),
            ],
            differ,
        )
        + "</section>"
        if differ
        else ""
    )
    failed = len(run.a.failures) + len(run.b.failures)
    notes: list[str] = []
    if run.skipped_questions:
        notes.append(f"not in both versions: {', '.join(run.skipped_questions)}")
    if failed:
        notes.append(f"{failed} failed decision(s) left out")
    return _page(
        title,
        chrome,
        f"""<p class="meta">{escape(run.a.question_set)} against {escape(run.b.question_set)} ·
model {escape(run.a.model)}{"".join(f" · {escape(n)}" for n in notes)}</p>
<div class="tiles">
{_tile(f"{o.agreement:.1%}", f"agreement on {o.items} items")}
{_tile(_kappa(o.kappa), "Cohen's kappa")}
{_tile(f"{o.expected_agreement:.1%}", "agreement expected by chance")}
{_tile(f"{len(run.disagreements)}", "items answered differently")}
</div>
<section class="section"><h2>By question</h2>
<p class="intro">Agreement compares the predicted answers. Kappa discounts the agreement two judges
would reach by chance with the same answer rates: 1 is full agreement, 0 is chance. The last row
pools every question, each answer counted with its question.</p>
{_table("agreement", head, rows)}
</section>
{differ_section}""",
    )
