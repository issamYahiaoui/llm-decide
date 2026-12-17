"""Arguments of the `llm-decide` command line: ask, calibrate, compare, lock."""

from __future__ import annotations

import argparse
from pathlib import Path

from llm_decide.adapters.json_logs import LOG_LEVELS

DEFAULT_LOCK = Path("questions/questions.lock.json")
DEFAULT_TEMPERATURES = Path("questions/temperatures.json")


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
    cache = p.add_mutually_exclusive_group()
    cache.add_argument(
        "--cache",
        metavar="DIR",
        help="answer repeated requests from this directory (default: LLM_DECIDE_CACHE_DIR)",
    )
    cache.add_argument("--no-cache", action="store_true", help="ignore LLM_DECIDE_CACHE_DIR")
    _log_option(p)


def _log_option(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--log-level",
        choices=LOG_LEVELS,
        help="JSON log lines on stderr, with the trace id (default: LLM_DECIDE_LOG_LEVEL, off)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-decide",
        description="`llm-decide` command line: ask, calibrate, compare, lock.",
    )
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
    cal.add_argument(
        "--budget-tokens",
        type=int,
        metavar="N",
        help="stop sending new requests once the run has spent N input plus output tokens",
    )
    cal.add_argument(
        "--progress", action="store_true", help="print a line to stderr as each item finishes"
    )
    _common(cal)

    cmp = sub.add_parser(
        "compare", help="agreement and Cohen's kappa between two question set versions"
    )
    cmp.add_argument("a", help="question set TOML or name@version, e.g. reviews@1.0.0")
    cmp.add_argument("b", help="the version to compare against it")
    cmp.add_argument("fixtures", help="labelled items (JSONL), the same as for calibrate")
    cmp.add_argument(
        "--sets-dir", default="questions", help="where to look up name@version (recursive)"
    )
    cmp.add_argument("--out", help="write the HTML report here")
    cmp.add_argument("--json", help="write the raw comparison as JSON here")
    _common(cmp)

    lock = sub.add_parser("lock", help="record or check question set fingerprints")
    lock.add_argument("sets", nargs="+")
    lock.add_argument("--check", action="store_true")
    lock.add_argument("--lock", default=str(DEFAULT_LOCK))
    _log_option(lock)
    return parser
