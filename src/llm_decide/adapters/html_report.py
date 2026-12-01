"""Self-contained HTML calibration report with an inline SVG reliability curve."""

from __future__ import annotations

from html import escape

from llm_decide.application.calibrate import CalibrationRun
from llm_decide.domain.calibration import Bin

_SIZE = 320
_PAD = 40
_LEFT = 60  # room for the y tick labels and the rotated axis title

_CSS = """
:root { --bg:#ffffff; --fg:#1b1f24; --muted:#59636e; --grid:#d1d9e0; --accent:#8250df;
        --ok:#1a7f37; --bad:#cf222e; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#0d1117; --fg:#e6edf3; --muted:#9198a1; --grid:#30363d; --accent:#a371f7;
          --ok:#3fb950; --bad:#f85149; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg);
       font:15px/1.5 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 860px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 22px; margin: 0 0 4px; } h2 { font-size: 17px; margin: 28px 0 8px; }
p.meta { color: var(--muted); margin: 0 0 16px; font-size: 13px; overflow-wrap:anywhere; }
.tiles { display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap:12px; }
.tile { border:1px solid var(--grid); border-radius:8px; padding:10px 12px; }
.tile b { display:block; font-size:22px; font-variant-numeric: tabular-nums; }
.tile span { color: var(--muted); font-size: 13px; }
svg { width:100%; max-width:420px; height:auto; display:block; }
svg text { fill: var(--muted); font-size: 11px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: right; padding: 4px 8px; border-bottom: 1px solid var(--grid); }
th:first-child, td:first-child { text-align: left; }
.wrap { overflow-x: auto; }
.ok { color: var(--ok); } .bad { color: var(--bad); }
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
            f'<line x1="{_x(0)}" y1="{_y(t)}" x2="{_x(1)}" y2="{_y(t)}" stroke="var(--grid)"/>'
            f'<text x="{_x(0) - 6}" y="{_y(t) + 4}" text-anchor="end">{t:.2f}</text>'
            f'<text x="{_x(t)}" y="{_SIZE - _PAD + 16}" text-anchor="middle">{t:.2f}</text>'
        )
    parts.append(
        f'<line x1="{_x(0)}" y1="{_y(0)}" x2="{_x(1)}" y2="{_y(1)}" '
        'stroke="var(--muted)" stroke-dasharray="4 4"/>'
    )
    filled = [
        b for b in bins if b.count and b.mean_confidence is not None and b.accuracy is not None
    ]
    points = " ".join(f"{_x(b.mean_confidence or 0):.1f},{_y(b.accuracy or 0):.1f}" for b in filled)
    if points:
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="var(--accent)" stroke-width="2"/>'
        )
    largest = max((b.count for b in filled), default=1)
    for b in filled:
        r = 3 + 5 * (b.count / largest)
        parts.append(
            f'<circle cx="{_x(b.mean_confidence or 0):.1f}" cy="{_y(b.accuracy or 0):.1f}" '
            f'r="{r:.1f}" fill="var(--accent)"><title>{b.count} items, confidence '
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


def render_report(run: CalibrationRun, title: str = "Calibration report") -> str:
    s = run.summary
    rows = "".join(
        f"<tr><td>{b.low:.1f} to {b.high:.1f}</td><td>{b.count}</td>"
        f"<td>{'' if b.mean_confidence is None else f'{b.mean_confidence:.3f}'}</td>"
        f"<td>{'' if b.accuracy is None else f'{b.accuracy:.3f}'}</td></tr>"
        for b in s.bins
    )
    items = "".join(
        f"<tr><td>{escape(p.item_id)}</td><td>{escape(p.predicted)}</td><td>{p.confidence:.3f}</td>"
        f'<td>{escape(p.label)}</td><td class="{"ok" if p.correct else "bad"}">'
        f"{'yes' if p.correct else 'no'}</td></tr>"
        for p in run.predictions
    )
    failures = "".join(
        f"<li>{escape(f.ref.question_id)}: {escape(f.kind.value)}: {escape(f.message)}</li>"
        for f in run.failures
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><style>{_CSS}</style></head>
<body><main>
<h1>{escape(title)}</h1>
<p class="meta">{escape(run.question_set)} · {escape(run.fingerprint[:23])}… ·
model {escape(run.model)} · method {escape(run.method)}</p>
<div class="tiles">
{_tile(f"{s.ece:.3f}", "expected calibration error")}
{_tile(f"{s.max_calibration_error:.3f}", "max calibration error")}
{_tile(f"{s.brier:.3f}", "Brier score")}
{_tile(f"{s.accuracy:.1%}", f"accuracy on {s.items} items")}
{_tile(f"{run.usage.requests}", "provider requests")}
</div>
<h2>Reliability curve</h2>
<p class="meta">Points on the dashed diagonal are perfectly calibrated. Below it: overconfident.
Point size is the number of items in the bin.</p>
{reliability_svg(s.bins)}
<h2>Bins</h2>
<div class="wrap"><table><thead><tr><th>confidence</th><th>items</th><th>mean confidence</th>
<th>accuracy</th></tr></thead><tbody>{rows}</tbody></table></div>
<h2>Items</h2>
<div class="wrap"><table><thead><tr><th>item</th><th>predicted</th><th>confidence</th>
<th>label</th><th>correct</th></tr></thead><tbody>{items}</tbody></table></div>
{f"<h2>Failures</h2><ul>{failures}</ul>" if failures else ""}
</main></body></html>
"""
