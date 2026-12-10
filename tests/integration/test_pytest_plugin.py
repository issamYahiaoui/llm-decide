"""The pytest plugin, driven through pytester: each test runs a small inner test suite."""

from __future__ import annotations

import importlib.metadata
import json
import shutil
from pathlib import Path

import pytest

INI = "[pytest]\nasyncio_default_fixture_loop_scope = function\n"

TRAJECTORY_IMPORT = """
import json
from pathlib import Path
TRAJECTORY = json.loads(Path(__file__).with_name("trajectory.json").read_text())
"""

# An inner conftest that swaps in a scripted fake: "Canberra" scores high, "Sydney" low.
SCRIPTED_CONFTEST = """
import pytest
from llm_decide import Decider, FakeProvider, Scripted, FailureKind

@pytest.fixture(scope="session")
def llm_decide_decider():
    return Decider(
        FakeProvider({
            "Final answer: Canberra": Scripted(distribution={"yes": 0.82, "no": 0.18}),
            "Final answer: Sydney": Scripted(distribution={"yes": 0.3, "no": 0.7}),
            "Final answer: timeout": Scripted(error=FailureKind.TIMEOUT),
        }),
        "fake-1",
    )
"""


@pytest.fixture
def suite(pytester: pytest.Pytester, root: Path) -> pytest.Pytester:
    """An inner project with the trajectory question set configured in its ini file."""
    shutil.copy(root / "questions/trajectory.toml", pytester.path / "trajectory.toml")
    shutil.copy(root / "fixtures/trajectory.json", pytester.path / "trajectory.json")
    pytester.makeini(INI + "llm_decide_question_set = trajectory.toml\n")
    return pytester


def test_registered_by_entry_point() -> None:
    plugins = importlib.metadata.entry_points(group="pytest11")
    assert any(ep.value == "llm_decide.pytest_plugin" for ep in plugins)


def test_pass_and_readable_failure(suite: pytest.Pytester) -> None:
    suite.makeconftest(SCRIPTED_CONFTEST)
    suite.makepyfile(
        TRAJECTORY_IMPORT
        + """
def test_completed(assert_judged):
    verdict = assert_judged(TRAJECTORY, "task_completed", threshold=0.7)
    assert verdict.score == 0.82

def test_wrong_answer(assert_judged):
    assert_judged({**TRAJECTORY, "final_answer": "Sydney"}, "task_completed", threshold=0.7)
"""
    )
    result = suite.runpytest()
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(
        [
            "E   *JudgeAssertionError: judge said no: trajectory@1.0.0 task_completed",
            "E*  question:     Did the agent complete the task, *",
            "E*  P(yes):       0.300, needs >= 0.700",
            "E*  method:       logprobs, model fake-1",
            "E*  trajectory:   run run-0001, task capital-of-australia, 2 steps, stopped: "
            "completed",
            "E*  tool errors:  1",
            "E*  final answer: Sydney",
            "*llm-decide judgements*",
            "2 judged: 1 passed, 1 below threshold, 0 could not decide",
        ]
    )
    # the failure points at the test's own line, not into the plugin
    result.stdout.fnmatch_lines(['>*assert_judged({*TRAJECTORY, "final_answer": "Sydney"}*'])
    result.stdout.no_fnmatch_line("*pytest_plugin.py*")


def test_provider_failure_never_passes(suite: pytest.Pytester) -> None:
    suite.makeconftest(SCRIPTED_CONFTEST)
    suite.makepyfile(
        TRAJECTORY_IMPORT
        + """
def test_timeout(assert_judged):
    assert_judged({**TRAJECTORY, "final_answer": "timeout"}, "task_completed")
"""
    )
    result = suite.runpytest()
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(
        [
            "E   *judge could not decide: trajectory@1.0.0 task_completed",
            "E*  failure:      timeout: *",
            "E*  model:        fake-1",
            "1 judged: 0 passed, 0 below threshold, 1 could not decide",
        ]
    )


def test_verbose_lists_every_judgement_and_records_properties(suite: pytest.Pytester) -> None:
    suite.makeconftest(SCRIPTED_CONFTEST)
    suite.makepyfile(
        TRAJECTORY_IMPORT
        + """
def test_completed(assert_judged):
    assert_judged(TRAJECTORY, "task_completed", threshold=0.7)
"""
    )
    result = suite.runpytest("-v", "--junitxml=report.xml")
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(
        [
            "PASS test_verbose_lists_every_judgement_and_records_properties.py::test_completed "
            "task_completed: P(yes)=0.820 threshold=0.7 via logprobs (trajectory@1.0.0)",
        ]
    )
    xml = (suite.path / "report.xml").read_text()
    assert 'name="llm_decide.task_completed"' in xml


def test_async_test(suite: pytest.Pytester) -> None:
    suite.makeconftest(SCRIPTED_CONFTEST)
    suite.makepyfile(
        TRAJECTORY_IMPORT
        + """
import pytest

@pytest.mark.asyncio
async def test_completed(assert_judged):
    assert assert_judged(TRAJECTORY, "task_completed", threshold=0.7).passed
"""
    )
    suite.runpytest().assert_outcomes(passed=1)


def test_default_decider_reads_the_environment(
    suite: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = suite.path / "script.json"
    script.write_text(json.dumps({"Canberra": {"distribution": {"yes": 0.9, "no": 0.1}}}))
    monkeypatch.setenv("LLM_DECIDE_PROVIDER", "fake")
    monkeypatch.setenv("LLM_DECIDE_MODEL", "judge-model")
    monkeypatch.setenv("LLM_DECIDE_FAKE_SCRIPT", str(script))
    suite.makepyfile(
        TRAJECTORY_IMPORT
        + """
def test_completed(assert_judged):
    verdict = assert_judged(TRAJECTORY, "task_completed", threshold=0.95)
"""
    )
    result = suite.runpytest()
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(
        [
            "E*  P(yes):       0.900, needs >= 0.950",
            "E*  method:       logprobs, model judge-model",
        ]
    )


def test_sampling_reports_samples_and_interval(suite: pytest.Pytester) -> None:
    suite.makeconftest(
        """
import pytest
from llm_decide import DecideOptions, Decider, FakeProvider, Scripted

@pytest.fixture(scope="session")
def llm_decide_decider():
    fake = FakeProvider({"Sydney": Scripted(distribution={"yes": 0.3, "no": 0.7})})
    return Decider(fake, "fake-1", DecideOptions(method="sampling", samples=20, seed=1))
"""
    )
    suite.makepyfile(
        TRAJECTORY_IMPORT
        + """
def test_wrong_answer(assert_judged):
    assert_judged({**TRAJECTORY, "final_answer": "Sydney"}, "task_completed", threshold=0.9)
"""
    )
    result = suite.runpytest()
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(
        ["E*  method:       sampling over 20 samples, 95% CI 0.* to 0.*, model fake-1"]
    )


def test_question_set_from_command_line(pytester: pytest.Pytester, root: Path) -> None:
    pytester.makeini(INI)
    pytester.makeconftest(SCRIPTED_CONFTEST)
    shutil.copy(root / "fixtures/trajectory.json", pytester.path / "trajectory.json")
    pytester.makepyfile(
        TRAJECTORY_IMPORT
        + """
def test_completed(assert_judged):
    assert_judged(TRAJECTORY, "task_completed", threshold=0.7)
"""
    )
    set_path = root / "questions/trajectory.toml"
    pytester.runpytest(f"--llm-decide-question-set={set_path}").assert_outcomes(passed=1)


def test_missing_question_set_is_explained(pytester: pytest.Pytester) -> None:
    pytester.makeini(INI)
    pytester.makepyfile(
        """
def test_completed(assert_judged):
    assert_judged({}, "task_completed")
"""
    )
    result = pytester.runpytest()
    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(["*assert_judged needs a question set*"])


def test_drifted_question_set_is_refused(suite: pytest.Pytester) -> None:
    lock = {"sets": {"trajectory@1.0.0": "sha256:" + "0" * 64}}
    (suite.path / "lock.json").write_text(json.dumps(lock))
    suite.makeini(INI + "llm_decide_question_set = trajectory.toml\nllm_decide_lock = lock.json\n")
    suite.makepyfile(
        """
def test_completed(assert_judged):
    pass
"""
    )
    result = suite.runpytest()
    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(["*llm-decide could not load question set*"])


def test_locked_question_set_is_accepted(suite: pytest.Pytester, root: Path) -> None:
    shutil.copy(root / "questions/questions.lock.json", suite.path / "lock.json")
    suite.makeini(INI + "llm_decide_question_set = trajectory.toml\nllm_decide_lock = lock.json\n")
    suite.makeconftest(SCRIPTED_CONFTEST)
    suite.makepyfile(
        TRAJECTORY_IMPORT
        + """
def test_completed(assert_judged):
    assert_judged(TRAJECTORY, "task_completed", threshold=0.7)
"""
    )
    suite.runpytest().assert_outcomes(passed=1)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        ('assert_judged(TRAJECTORY, "no_such_question")', "*has no question 'no_such_question'*"),
        ('assert_judged({"steps": []}, "task_completed")', "*assert_judged: *validation error*"),
    ],
)
def test_bad_arguments_fail_readably(suite: pytest.Pytester, call: str, message: str) -> None:
    suite.makeconftest(SCRIPTED_CONFTEST)
    suite.makepyfile(TRAJECTORY_IMPORT + f"\ndef test_it(assert_judged):\n    {call}\n")
    result = suite.runpytest()
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines([message])
