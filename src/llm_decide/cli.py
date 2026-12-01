"""`llm-decide` command line: ask, calibrate, lock."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import ValidationError

from llm_decide.adapters.fake import FakeProvider, Scripted
from llm_decide.adapters.files import (
    dump_json,
    load_fixtures,
    load_lock,
    load_question_set,
    load_script,
    load_verified,
    save_lock,
)
from llm_decide.adapters.html_report import render_report
from llm_decide.application.calibrate import CalibrationRun, calibrate
from llm_decide.application.decide import DecideOptions, Decider
from llm_decide.application.ports import ChatProvider
from llm_decide.config import Settings
from llm_decide.domain.outcome import QuestionRef
from llm_decide.domain.question_set import QuestionSetDriftError
from llm_decide.domain.questions import OneOf, Scale, YesNo
from llm_decide.terminal import format_calibration, format_outcome

DEFAULT_LOCK = Path("questions/questions.lock.json")


def make_provider(settings: Settings, script: Mapping[str, Scripted] | None = None) -> ChatProvider:
    if settings.provider == "fake":
        # the explicit script (calibration fixtures) is matched before the file script
        merged = (
            {**(script or {}), **load_script(settings.fake_script)}
            if settings.fake_script
            else script
        )
        return FakeProvider(merged, supports_logprobs=settings.supports_logprobs)
    from llm_decide.adapters.openai_chat import OpenAIChatProvider  # optional extra

    return OpenAIChatProvider(
        base_url=settings.base_url,
        api_key=settings.api_key.get_secret_value() if settings.api_key else None,
        supports_logprobs=settings.supports_logprobs,
        max_tokens_param=settings.max_tokens_param,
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


async def _ask(args: argparse.Namespace) -> int:
    question, ref = _question(args)
    settings = _settings(args)
    decider = Decider(make_provider(settings), settings.model, _options(args))
    outcome = await decider.decide(question, args.subject, ref)
    print(outcome.model_dump_json(indent=2) if args.json else format_outcome(question, outcome))
    return 0 if outcome.ok else 1


async def _run_calibration(args: argparse.Namespace) -> CalibrationRun:
    qs = load_verified(Path(args.set), Path(args.lock))
    fixtures = load_fixtures(Path(args.fixtures))
    script = {f.subject: f.scripted for f in fixtures if f.scripted is not None}
    settings = _settings(args)
    decider = Decider(make_provider(settings, script), settings.model, _options(args))
    return await calibrate(decider, qs, fixtures, settings.model)


def _calibrate(args: argparse.Namespace) -> int:
    run = asyncio.run(_run_calibration(args))
    print(format_calibration(run))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(render_report(run))
        print(f"report: {args.out}")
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
    p.add_argument("--provider", choices=["fake", "openai"], help="default: LLM_DECIDE_PROVIDER")
    p.add_argument("--model", help="default: LLM_DECIDE_MODEL")
    p.add_argument("--method", choices=["auto", "logprobs", "sampling"], default="auto")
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
    _common(ask)

    cal = sub.add_parser("calibrate", help="calibration report on a labelled fixture set")
    cal.add_argument("fixtures")
    cal.add_argument("--set", required=True)
    cal.add_argument("--out", help="write the HTML report here")
    cal.add_argument("--json", help="write the raw run as JSON here")
    _common(cal)

    lock = sub.add_parser("lock", help="record or check question set fingerprints")
    lock.add_argument("sets", nargs="+")
    lock.add_argument("--check", action="store_true")
    lock.add_argument("--lock", default=str(DEFAULT_LOCK))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "lock":
            return _lock(args)
        if args.command == "ask":
            return asyncio.run(_ask(args))
        return _calibrate(args)
    except (QuestionSetDriftError, ValidationError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
