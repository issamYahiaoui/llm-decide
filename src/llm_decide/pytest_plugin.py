"""pytest plugin: judge agent trajectories inside ordinary tests.

Installed with the package and registered through the `pytest11` entry point, so the fixtures
below are available in any test suite once `llm-decide` is installed:

    def test_agent_finishes(assert_judged):
        assert_judged(trajectory, "task_completed", threshold=0.7)

The question set comes from the `llm_decide_question_set` ini option (or
`--llm-decide-question-set`); the provider and model from the same `LLM_DECIDE_*` environment
as the command line. Override the `llm_decide_decider` or `llm_decide_question_set` fixture to
supply your own.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
from collections.abc import Coroutine
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from llm_decide.adapters.files import load_question_set, load_verified
from llm_decide.adapters.trajectory_judge import JudgeVerdict, Trajectory, TrajectoryJudge
from llm_decide.application.decide import Decider
from llm_decide.config import Settings
from llm_decide.domain.outcome import Decision
from llm_decide.domain.question_set import QuestionSet, QuestionSetDriftError
from llm_decide.wiring import make_cache, make_provider

_SET_OPTION = "llm_decide_question_set"
_LOCK_OPTION = "llm_decide_lock"
_ANSWER_CHARS = 160


class JudgeAssertionError(AssertionError):
    """A judge scored a trajectory below its threshold, or could not score it at all."""

    def __init__(self, message: str, verdict: JudgeVerdict) -> None:
        super().__init__(message)
        self.verdict = verdict


@dataclass
class _Tally:
    passed: int = 0
    below: int = 0
    undecided: int = 0
    lines: list[str] = field(default_factory=list[str])


_tally_key = pytest.StashKey[_Tally]()


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("llm-decide", "judging agent trajectories with llm-decide")
    group.addoption(
        "--llm-decide-question-set",
        dest=_SET_OPTION,
        metavar="PATH",
        help="question set TOML for assert_judged (default: the llm_decide_question_set ini)",
    )
    parser.addini(_SET_OPTION, "question set TOML for assert_judged, relative to the rootdir")
    parser.addini(
        _LOCK_OPTION,
        "question lock JSON; when set, a question set that drifted from it is refused",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.stash[_tally_key] = _Tally()


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    tally = terminalreporter.config.stash.get(_tally_key, None)
    if tally is None or not tally.lines:
        return
    terminalreporter.section("llm-decide judgements")
    if terminalreporter.verbosity > 0:
        for line in tally.lines:
            terminalreporter.line(line)
    total = tally.passed + tally.below + tally.undecided
    terminalreporter.line(
        f"{total} judged: {tally.passed} passed, {tally.below} below threshold, "
        f"{tally.undecided} could not decide"
    )


@pytest.fixture(scope="session")
def llm_decide_decider() -> Decider:
    """The decider behind `assert_judged`, configured from `LLM_DECIDE_*` (fake by default)."""
    settings = Settings()
    return Decider(make_provider(settings), settings.model, cache=make_cache(settings))


@pytest.fixture(scope="session")
def llm_decide_question_set(pytestconfig: pytest.Config) -> QuestionSet:
    """The question set named by `--llm-decide-question-set` or the ini option."""
    value = pytestconfig.getoption(_SET_OPTION) or pytestconfig.getini(_SET_OPTION)
    if not value:
        pytest.fail(
            "assert_judged needs a question set: set `llm_decide_question_set` in your pytest "
            "configuration or pass --llm-decide-question-set PATH",
            pytrace=False,
        )
    path = _resolve(pytestconfig, str(value))
    lock = pytestconfig.getini(_LOCK_OPTION)
    try:
        if lock:
            return load_verified(path, _resolve(pytestconfig, str(lock)))
        return load_question_set(path)
    except (OSError, ValidationError, QuestionSetDriftError) as exc:
        pytest.fail(f"llm-decide could not load question set {path}: {exc}", pytrace=False)


@pytest.fixture
def assert_judged(
    request: pytest.FixtureRequest,
    llm_decide_decider: Decider,
    llm_decide_question_set: QuestionSet,
) -> AssertJudged:
    """Call it like an assertion: `assert_judged(trajectory, "task_completed", threshold=0.7)`."""
    item = request.node
    assert isinstance(item, pytest.Item)
    return AssertJudged(llm_decide_decider, llm_decide_question_set, item)


class AssertJudged:
    """Asks a yes/no question about a trajectory and fails the test when P(yes) is too low."""

    def __init__(self, decider: Decider, question_set: QuestionSet, node: pytest.Item) -> None:
        self._decider = decider
        self._qs = question_set
        self._node = node

    def __call__(
        self,
        trajectory: Trajectory | dict[str, Any],
        question_id: str,
        threshold: float = 0.5,
    ) -> JudgeVerdict:
        __tracebackhide__ = True
        try:
            judge = TrajectoryJudge(self._decider, self._qs, question_id, threshold)
            t = (
                trajectory
                if isinstance(trajectory, Trajectory)
                else Trajectory.model_validate(trajectory)
            )
        except (KeyError, TypeError, ValidationError) as exc:
            pytest.fail(f"assert_judged: {exc}", pytrace=False)
        verdict = _run(judge.judge(t))
        self._record(question_id, verdict)
        if not verdict.passed:
            raise JudgeAssertionError(failure_message(self._qs, question_id, t, verdict), verdict)
        return verdict

    def _record(self, question_id: str, verdict: JudgeVerdict) -> None:
        self._node.user_properties.append((f"llm_decide.{question_id}", verdict.explain()))
        tally = self._node.config.stash.get(_tally_key, None)
        if tally is None:
            return
        if verdict.score is None:
            tally.undecided += 1
            mark = "UNDECIDED"
        elif verdict.passed:
            tally.passed += 1
            mark = "PASS"
        else:
            tally.below += 1
            mark = "BELOW"
        tally.lines.append(f"{mark} {self._node.nodeid} {question_id}: {verdict.explain()}")


def failure_message(
    question_set: QuestionSet, question_id: str, trajectory: Trajectory, verdict: JudgeVerdict
) -> str:
    """What a reader needs to see when a judgement fails, one fact per line."""
    o = verdict.outcome
    head = f"{question_set.key} {question_id}"
    lines = [
        f"judge said no: {head}" if verdict.score is not None else f"judge could not decide: {head}"
    ]
    lines.append(f"  question:     {question_set.get(question_id).text}")
    if isinstance(o, Decision):
        lines.append(f"  P(yes):       {verdict.score:.3f}, needs >= {verdict.threshold:.3f}")
        lines.append(f"  method:       {_method(o)}, model {o.model}")
    else:
        lines.append(f"  failure:      {o.kind.value}: {o.message}")
        lines.append(f"  model:        {o.model}")
    lines.append(
        f"  trajectory:   run {trajectory.run_id}, task {trajectory.task_id}, "
        f"{len(trajectory.steps)} steps, stopped: {trajectory.stop_reason}"
    )
    errors = sum(1 for s in trajectory.steps if s.error)
    if errors:
        lines.append(f"  tool errors:  {errors}")
    lines.append(f"  final answer: {_clip(trajectory.final_answer)}")
    return "\n".join(lines)


def _method(decision: Decision) -> str:
    d = decision.distribution
    yes = d.intervals.get("yes") if d.intervals else None
    if d.samples is not None and yes is not None:
        return f"{d.method} over {d.samples} samples, 95% CI {yes.low:.3f} to {yes.high:.3f}"
    return d.method


def _clip(text: str) -> str:
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= _ANSWER_CHARS else one_line[:_ANSWER_CHARS] + "…"


def _resolve(config: pytest.Config, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else config.rootpath / path


def _run(coro: Coroutine[Any, Any, JudgeVerdict]) -> JudgeVerdict:
    """Run the judge from a plain test, or from an async test without touching its loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()
