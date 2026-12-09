"""`llm-decide` command line: ask, calibrate, lock."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from llm_decide.adapters.fake import FakeProvider, Scripted
from llm_decide.adapters.files import (
    dump_json,
    load_fixtures,
    load_lock,
    load_question_set,
    load_script,
    load_temperatures,
    load_verified,
    save_lock,
    save_temperatures,
)
from llm_decide.adapters.html_report import render_report
from llm_decide.application.calibrate import CalibrationRun, calibrate, with_fitted_temperature
from llm_decide.application.decide import DecideOptions, Decider
from llm_decide.application.ports import ChatProvider, LabelScorer
from llm_decide.config import OTLP_ENDPOINT_VARS, Settings
from llm_decide.domain.outcome import Decision, QuestionRef
from llm_decide.domain.question_set import QuestionSetDriftError
from llm_decide.domain.questions import OneOf, Scale, YesNo
from llm_decide.domain.temperature import TemperatureMismatchError, scale_distribution
from llm_decide.terminal import format_calibration, format_outcome

if TYPE_CHECKING:
    from llm_decide.adapters.otel import Telemetry

DEFAULT_LOCK = Path("questions/questions.lock.json")
DEFAULT_TEMPERATURES = Path("questions/temperatures.json")


def make_telemetry() -> Telemetry | None:
    """Telemetry is off unless an OTLP endpoint is set; then it needs the `otel` extra."""
    if not any(os.environ.get(var) for var in OTLP_ENDPOINT_VARS):
        return None
    try:
        from llm_decide.adapters.otel import Telemetry  # optional extra
    except ImportError:
        print("warning: OTLP endpoint set but the `otel` extra is missing", file=sys.stderr)
        return None
    return Telemetry.from_env()


def make_provider(settings: Settings, script: Mapping[str, Scripted] | None = None) -> ChatProvider:
    if settings.provider == "fake":
        # the explicit script (calibration fixtures) is matched before the file script
        merged = (
            {**(script or {}), **load_script(settings.fake_script)}
            if settings.fake_script
            else script
        )
        return FakeProvider(merged, supports_logprobs=settings.supports_logprobs)
    api_key = settings.api_key.get_secret_value() if settings.api_key else None
    if settings.provider == "anthropic":
        from llm_decide.adapters.anthropic_messages import (  # optional extra
            AnthropicMessagesProvider,
        )

        return AnthropicMessagesProvider(
            base_url=settings.base_url,
            api_key=api_key,
            effort=settings.effort,
            min_output_tokens=settings.min_output_tokens,
        )
    from llm_decide.adapters.openai_chat import OpenAIChatProvider  # optional extra

    return OpenAIChatProvider(
        base_url=settings.base_url,
        api_key=api_key,
        supports_logprobs=settings.supports_logprobs,
        max_tokens_param=settings.max_tokens_param,
    )


def make_scorer(settings: Settings, provider: ChatProvider) -> LabelScorer | None:
    """The label scorer for `--method likelihood`: the fake scores itself; OpenAI-compatible
    endpoints score through `/v1/completions` on the same base URL. Anthropic has none."""
    if isinstance(provider, FakeProvider):
        return provider
    if settings.provider != "openai":
        return None
    from llm_decide.adapters.openai_completions import OpenAICompletionsScorer  # optional extra

    api_key = settings.api_key.get_secret_value() if settings.api_key else None
    return OpenAICompletionsScorer(base_url=settings.base_url, api_key=api_key)


def _decider(
    args: argparse.Namespace,
    settings: Settings,
    provider: ChatProvider,
    telemetry: Telemetry | None,
) -> Decider:
    scorer = make_scorer(settings, provider) if args.method == "likelihood" else None
    return Decider(_traced(provider, telemetry), settings.model, _options(args), scorer=scorer)


def _options(args: argparse.Namespace) -> DecideOptions:
    return DecideOptions(
        method=args.method, samples=args.samples, concurrency=args.concurrency, seed=args.seed
    )


def _settings(args: argparse.Namespace) -> Settings:
    settings = Settings()
    overrides: dict[str, object] = {
        k: v for k, v in (("provider", args.provider), ("model", args.model)) if v
    }
    if args.no_logprobs:
        overrides["supports_logprobs"] = False
    if args.fake_script:
        overrides["fake_script"] = Path(args.fake_script)
    return settings.model_copy(update=overrides)


def _question(args: argparse.Namespace) -> tuple[YesNo | OneOf | Scale, QuestionRef | None]:
    if args.set:
        qs = load_verified(Path(args.set), Path(args.lock))
        q = qs.get(args.question)
        ref = QuestionRef(
            question_id=q.id, question_set=qs.name, version=qs.version, fingerprint=qs.fingerprint
        )
        return q, ref
    if args.yes_no:
        return YesNo(id="adhoc", text=args.yes_no), None
    if args.one_of:
        return OneOf(id="adhoc", text=args.one_of, options=tuple(args.options.split(","))), None
    if args.scale:
        return Scale(id="adhoc", text=args.scale, low=args.low, high=args.high), None
    raise SystemExit("give a question: --yes-no, --one-of, --scale, or --set with --question")


def _traced(provider: ChatProvider, telemetry: Telemetry | None) -> ChatProvider:
    return telemetry.instrument(provider) if telemetry else provider


async def _ask(args: argparse.Namespace, telemetry: Telemetry | None) -> int:
    question, ref = _question(args)
    settings = _settings(args)
    # look the temperature up first, so a missing one costs no provider call
    temperature = (
        _fitted_temperature(ref, settings.model, Path(args.temperatures))
        if args.calibrated
        else None
    )
    provider = make_provider(settings)
    decider = _decider(args, settings, provider, telemetry)
    outcome = await decider.decide(question, args.subject, ref)
    if temperature is not None and isinstance(outcome, Decision):
        outcome = outcome.model_copy(
            update={"distribution": scale_distribution(outcome.distribution, temperature)}
        )
    if args.json:
        print(outcome.model_dump_json(indent=2))
    else:
        print(format_outcome(question, outcome))
        if temperature is not None:
            print(f"  calibrated with temperature {temperature:.3f} ({args.temperatures})")
    return 0 if outcome.ok else 1


def _fitted_temperature(ref: QuestionRef | None, model: str, path: Path) -> float:
    """The temperature fitted for this question set version and model."""
    if ref is None or ref.question_set is None:
        raise SystemExit("--calibrated needs a question from --set")
    set_key = f"{ref.question_set}@{ref.version}"
    return load_temperatures(path).lookup(set_key, ref.fingerprint or "", model).temperature


async def _run_calibration(args: argparse.Namespace, telemetry: Telemetry | None) -> CalibrationRun:
    qs = load_verified(Path(args.set), Path(args.lock))
    fixtures = load_fixtures(Path(args.fixtures))
    script = {f.subject: f.scripted for f in fixtures if f.scripted is not None}
    settings = _settings(args)
    provider = make_provider(settings, script)
    decider = _decider(args, settings, provider, telemetry)
    return await calibrate(decider, qs, fixtures, settings.model)


def _calibrate(args: argparse.Namespace, telemetry: Telemetry | None) -> int:
    run = asyncio.run(_run_calibration(args, telemetry))
    if args.fit_temperature:
        run = with_fitted_temperature(run)
        path = Path(args.temperatures)
        table = load_temperatures(path).with_fit(
            run.question_set, run.model, run.stored_temperature()
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        save_temperatures(table, path)
    if telemetry:
        from llm_decide.adapters.vcs import current_commit

        telemetry.record_calibration(run, current_commit())
    print(format_calibration(run))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(render_report(run))
        print(f"report: {args.out}")
    if run.temperature:
        print(f"temperature: {args.temperatures}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        dump_json(run.model_dump(mode="json"), Path(args.json))
    return 0 if not run.failures else 1


def _lock(args: argparse.Namespace) -> int:
    lock_path = Path(args.lock)
    lock = load_lock(lock_path)
    for path in args.sets:
        qs = load_question_set(Path(path))
        if args.check:
            if lock.sets.get(qs.key) != qs.fingerprint:
                lock.verify(qs)
                print(f"{qs.key} is not locked; run `llm-decide lock {path}`", file=sys.stderr)
                return 1
            print(f"ok {qs.key}")
        else:
            lock = lock.with_set(qs)
            print(f"locked {qs.key} {qs.fingerprint}")
    if not args.check:
        save_lock(lock, lock_path)
    return 0


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--provider",
        choices=["fake", "openai", "anthropic"],
        help="default: LLM_DECIDE_PROVIDER",
    )
    p.add_argument("--model", help="default: LLM_DECIDE_MODEL")
    p.add_argument(
        "--method",
        choices=["auto", "logprobs", "sampling", "likelihood"],
        default="auto",
        help="likelihood: score each option's full label (needs prompt log-probabilities)",
    )
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--seed", type=int)
    p.add_argument("--no-logprobs", action="store_true", help="provider has no log-probabilities")
    p.add_argument("--fake-script", help="JSON of scripted fake answers by input substring")
    p.add_argument("--lock", default=str(DEFAULT_LOCK))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-decide", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="ask one typed question about a subject")
    ask.add_argument("subject")
    ask.add_argument("--yes-no", metavar="QUESTION")
    ask.add_argument("--one-of", metavar="QUESTION")
    ask.add_argument("--options", default="", help="comma-separated, with --one-of")
    ask.add_argument("--scale", metavar="QUESTION")
    ask.add_argument("--low", type=int, default=1)
    ask.add_argument("--high", type=int, default=5)
    ask.add_argument("--set", help="question set TOML")
    ask.add_argument("--question", help="question id within --set")
    ask.add_argument("--json", action="store_true")
    ask.add_argument(
        "--calibrated",
        action="store_true",
        help="apply the temperature fitted for this question set version and model",
    )
    ask.add_argument("--temperatures", default=str(DEFAULT_TEMPERATURES))
    _common(ask)

    cal = sub.add_parser("calibrate", help="calibration report on a labelled fixture set")
    cal.add_argument("fixtures")
    cal.add_argument("--set", required=True)
    cal.add_argument("--out", help="write the HTML report here")
    cal.add_argument("--json", help="write the raw run as JSON here")
    cal.add_argument(
        "--fit-temperature",
        action="store_true",
        help="fit a temperature on the fixtures, report ECE before and after, and store it",
    )
    cal.add_argument(
        "--temperatures",
        default=str(DEFAULT_TEMPERATURES),
        help="where fitted temperatures are stored, by question set version and model",
    )
    _common(cal)

    lock = sub.add_parser("lock", help="record or check question set fingerprints")
    lock.add_argument("sets", nargs="+")
    lock.add_argument("--check", action="store_true")
    lock.add_argument("--lock", default=str(DEFAULT_LOCK))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "lock":
        return _run(lambda: _lock(args))
    telemetry = make_telemetry()
    try:
        if args.command == "ask":
            return _run(lambda: asyncio.run(_ask(args, telemetry)))
        return _run(lambda: _calibrate(args, telemetry))
    finally:
        if telemetry:
            telemetry.shutdown()


def _run(command: Callable[[], int]) -> int:
    try:
        return command()
    except (
        QuestionSetDriftError,
        TemperatureMismatchError,
        ValidationError,
        KeyError,
        ValueError,
        OSError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
