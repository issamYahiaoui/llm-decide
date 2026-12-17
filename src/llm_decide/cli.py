"""`llm-decide` command line: ask, calibrate, compare, lock."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from llm_decide.adapters.files import (
    dump_json,
    load_fixtures,
    load_lock,
    load_question_set,
    load_temperatures,
    load_verified,
    resolve_set,
    save_lock,
    save_temperatures,
)
from llm_decide.adapters.html_report import render_comparison, render_report
from llm_decide.adapters.json_logs import (
    LOGGER_NAME,
    LoggedProvider,
    configure_logging,
    remove_logging,
)
from llm_decide.application.calibrate import CalibrationRun, calibrate, with_fitted_temperature
from llm_decide.application.compare import ComparisonRun, compare
from llm_decide.application.decide import DecideOptions, Decider
from llm_decide.application.ports import ChatProvider
from llm_decide.cli_args import build_parser
from llm_decide.config import OTLP_ENDPOINT_VARS, Settings
from llm_decide.domain.batch import BatchProgress
from llm_decide.domain.outcome import Decision, QuestionRef
from llm_decide.domain.question_set import QuestionSetDriftError
from llm_decide.domain.questions import OneOf, Scale, YesNo
from llm_decide.domain.temperature import TemperatureMismatchError, scale_distribution
from llm_decide.terminal import (
    format_calibration,
    format_comparison,
    format_outcome,
    format_progress,
)
from llm_decide.wiring import make_cache, make_provider, make_scorer

if TYPE_CHECKING:
    from llm_decide.adapters.otel import Telemetry

_log = logging.getLogger(f"{LOGGER_NAME}.cli")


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


def _decider(
    args: argparse.Namespace,
    settings: Settings,
    provider: ChatProvider,
    telemetry: Telemetry | None,
) -> Decider:
    scorer = make_scorer(settings, provider) if args.method == "likelihood" else None
    return Decider(
        _traced(provider, telemetry),
        settings.model,
        _options(args),
        scorer=scorer,
        cache=make_cache(settings),
    )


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
    if args.cache:
        overrides["cache_dir"] = Path(args.cache)
    if args.no_cache:
        overrides["cache_dir"] = None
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
    """Instrument the provider (SDK integrations look at its type), then log around it."""
    return LoggedProvider(telemetry.instrument(provider) if telemetry else provider)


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
    return await calibrate(
        decider,
        qs,
        fixtures,
        settings.model,
        budget_tokens=args.budget_tokens,
        on_progress=_print_progress if args.progress else None,
    )


def _print_progress(progress: BatchProgress) -> None:
    print(format_progress(progress), file=sys.stderr, flush=True)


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
    _log.info(
        "calibration.result",
        extra={
            "llm_decide.question_set": run.question_set,
            "gen_ai.request.model": run.model,
            "llm_decide.items": run.summary.items,
            "llm_decide.failures": len(run.failures),
            "llm_decide.calibration.ece": run.summary.ece,
        },
    )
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


async def _run_comparison(args: argparse.Namespace, telemetry: Telemetry | None) -> ComparisonRun:
    """No fixture script here: the fake answers each prompt from its hash, so a reworded
    question gets its own answers instead of the label-specific ones both versions would share."""
    lock = Path(args.lock)
    set_a = load_verified(resolve_set(args.a, args.sets_dir), lock)
    set_b = load_verified(resolve_set(args.b, args.sets_dir), lock)
    fixtures = load_fixtures(Path(args.fixtures))
    settings = _settings(args)
    decider = _decider(args, settings, make_provider(settings), telemetry)
    return await compare(decider, set_a, set_b, fixtures, settings.model)


def _compare(args: argparse.Namespace, telemetry: Telemetry | None) -> int:
    run = asyncio.run(_run_comparison(args, telemetry))
    print(format_comparison(run))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(render_comparison(run))
        print(f"report: {args.out}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        dump_json(run.model_dump(mode="json"), Path(args.json))
    return 0 if not (run.a.failures or run.b.failures) else 1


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


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        level = args.log_level or Settings().log_level
    except ValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    handler = configure_logging(level, sys.stderr)
    telemetry = None if args.command == "lock" else make_telemetry()
    try:
        return _observed(args.command, _command(args, telemetry), telemetry)
    finally:
        if telemetry:
            telemetry.shutdown()
        remove_logging(handler)


def _command(args: argparse.Namespace, telemetry: Telemetry | None) -> Callable[[], int]:
    if args.command == "lock":
        return lambda: _lock(args)
    if args.command == "ask":
        return lambda: asyncio.run(_ask(args, telemetry))
    if args.command == "compare":
        return lambda: _compare(args, telemetry)
    return lambda: _calibrate(args, telemetry)


def _observed(name: str, command: Callable[[], int], telemetry: Telemetry | None) -> int:
    """Run a command inside its run span (when telemetry is on), logging its start and end."""
    with telemetry.run_span(name) if telemetry else nullcontext() as span:
        started = time.monotonic()
        _log.info("run.start", extra={"llm_decide.command": name})
        code = _run(command)
        duration_ms = round((time.monotonic() - started) * 1000, 3)
        _log.info(
            "run.end",
            extra={
                "llm_decide.command": name,
                "process.exit.code": code,
                "duration_ms": duration_ms,
            },
        )
        if telemetry and span is not None:
            telemetry.record_exit(span, code)
    return code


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
        _log.error("run.error", extra={"error.type": type(exc).__name__})
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
