"""Plain-text rendering for the CLI: bars, intervals, calibration and agreement summaries."""

from __future__ import annotations

from llm_decide.application.calibrate import CalibrationRun
from llm_decide.application.compare import ComparisonRun
from llm_decide.domain.agreement import Agreement
from llm_decide.domain.batch import BatchProgress
from llm_decide.domain.outcome import Decision, FailureKind, Outcome
from llm_decide.domain.questions import OneOf, Scale, YesNo, label_for

_BAR = 30


def _bar(p: float, width: int = _BAR) -> str:
    full = round(p * width)
    return "█" * full + "·" * (width - full)


def format_outcome(question: YesNo | OneOf | Scale, outcome: Outcome) -> str:
    if not isinstance(outcome, Decision):
        return f"✗ {outcome.kind.value}: {outcome.message}"
    d = outcome.distribution
    width = max(len(label_for(question, k)) for k in d.probabilities)
    lines: list[str] = []
    for key, p in d.probabilities.items():
        mark = "→" if key == outcome.answer else " "
        interval = ""
        if d.intervals is not None:
            i = d.intervals[key]
            interval = f"  [{i.low:.2f}, {i.high:.2f}]"
        lines.append(f"{mark} {label_for(question, key):<{width}}  {_bar(p)}  {p:6.1%}{interval}")
    match d.method:
        case "logprobs":
            how = f"log-probabilities, {d.coverage:.1%} of mass on valid keys"
        case "likelihood":
            how = f"label likelihood, {d.coverage:.1%} of mass on the full labels"
        case "sampling":
            how = f"sampling, n={d.samples}, 95% Wilson intervals"
    if isinstance(question, Scale):
        lines.append(f"  expected score {d.expected():.2f}")
    u = outcome.usage
    lines.append(
        f"  {how} · {u.requests} request(s) · {u.input_tokens} in / {u.output_tokens} out tokens"
        f" · {outcome.duration_ms:.0f} ms" + (" · from cache" if outcome.cached else "")
    )
    if outcome.ref.question_set:
        lines.append(
            f"  {outcome.ref.question_set}@{outcome.ref.version} {outcome.ref.fingerprint or ''}"[
                :90
            ]
        )
    return "\n".join(lines)


def format_progress(p: BatchProgress) -> str:
    """One line per finished decision, for stderr while a batch runs."""
    tokens = f"{p.tokens:,} tokens"
    if p.budget_tokens is not None:
        tokens += f" of {p.budget_tokens:,}"
    return f"decided {p.done}/{p.total} · {p.failed} failed · {p.cached} cached · {tokens}"


def format_calibration(run: CalibrationRun) -> str:
    s = run.summary
    lines = [
        f"{run.question_set}  model={run.model}  method={run.method}",
        f"items {s.items}  accuracy {s.accuracy:.1%}  ECE {s.ece:.3f}  "
        f"MCE {s.max_calibration_error:.3f}  Brier {s.brier:.3f}",
        "",
        "confidence   items  stated  observed",
    ]
    for b in s.bins:
        if b.count and b.mean_confidence is not None and b.accuracy is not None:
            lines.append(
                f"{b.low:.1f}-{b.high:.1f}     {b.count:5d}  {b.mean_confidence:6.2f}  "
                f"{b.accuracy:8.2f}  {_bar(b.accuracy, 20)}"
            )
    if run.temperature:
        t, after = run.temperature, run.temperature.summary
        lines += [
            "",
            f"temperature {t.temperature:.3f}, fitted on these {s.items} items (in-sample)",
            f"  ECE    {s.ece:.3f} -> {after.ece:.3f}",
            f"  MCE    {s.max_calibration_error:.3f} -> {after.max_calibration_error:.3f}",
            f"  Brier  {s.brier:.3f} -> {after.brier:.3f}",
            f"  NLL    {t.nll_before:.3f} -> {t.nll_after:.3f}",
        ]
    if run.failures:
        lines.append(f"{len(run.failures)} failure(s)")
        stopped = sum(f.kind is FailureKind.BUDGET_EXCEEDED for f in run.failures)
        if stopped:
            lines.append(f"  {stopped} not sent: the token budget was spent")
    return "\n".join(lines)


def _agreement_line(name: str, a: Agreement, width: int) -> str:
    kappa = "n/a" if a.kappa is None else f"{a.kappa:6.3f}"
    return (
        f"{name:<{width}}  {a.items:5d}  {a.agreement:8.1%}  {kappa:>6}  "
        f"{a.accuracy_a:6.1%}  {a.accuracy_b:6.1%}"
    )


def format_comparison(run: ComparisonRun) -> str:
    o = run.overall
    names = [q.question_id for q in run.questions] + ["all questions"]
    width = max(len(n) for n in names)
    kappa = "n/a" if o.kappa is None else f"{o.kappa:.3f}"
    lines = [
        f"{run.a.question_set} against {run.b.question_set}  model={run.a.model}",
        f"agreement {o.agreement:.1%} on {o.items} items  Cohen's kappa {kappa}  "
        f"(chance {o.expected_agreement:.1%})",
        "",
        f"{'question':<{width}}  items  agreement   kappa   acc A   acc B",
        *(_agreement_line(q.question_id, q.agreement, width) for q in run.questions),
        _agreement_line("all questions", o, width),
    ]
    if run.disagreements:
        lines += ["", f"{len(run.disagreements)} item(s) answered differently:"]
        lines += [
            f"  {p.item_id}  {p.question_id}  {p.a} ({p.confidence_a:.2f}) -> "
            f"{p.b} ({p.confidence_b:.2f})  label {p.label}"
            for p in run.disagreements
        ]
    if run.skipped_questions:
        lines.append(f"not in both versions, skipped: {', '.join(run.skipped_questions)}")
    failed = len(run.a.failures) + len(run.b.failures)
    if failed:
        lines.append(f"{failed} failure(s) left out")
    return "\n".join(lines)
