from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_decide import Decider, FakeProvider, QuestionSet, Scripted, TrajectoryJudge
from llm_decide.adapters.files import load_question_set
from llm_decide.adapters.trajectory_judge import Trajectory, render_trajectory


@pytest.fixture
def qs(root: Path) -> QuestionSet:
    return load_question_set(root / "questions/trajectory.toml")


@pytest.fixture
def trajectory(root: Path) -> dict[str, object]:
    return json.loads((root / "fixtures/trajectory.json").read_text())


def test_render_includes_steps_errors_and_answer(trajectory: dict[str, object]) -> None:
    text = render_trajectory(Trajectory.model_validate(trajectory))
    assert "search" in text
    assert "Final answer:" in text
    assert "error: HTTP 503" in text


def test_judge_scores_with_p_yes(qs: QuestionSet, trajectory: dict[str, object]) -> None:
    fake = FakeProvider({"Final answer": Scripted(distribution={"yes": 0.82, "no": 0.18})})
    judge = TrajectoryJudge(Decider(fake, "m"), qs, "task_completed", threshold=0.7)
    verdict = judge.judge_sync(trajectory)
    assert verdict.score == pytest.approx(0.82)
    assert verdict.passed
    assert "trajectory@1.0.0" in verdict.explain()
    # the same judge can be reused across event loops
    assert judge.judge_sync(trajectory).score == pytest.approx(0.82)


def test_judge_failure_does_not_pass(qs: QuestionSet, trajectory: dict[str, object]) -> None:
    from llm_decide import FailureKind

    fake = FakeProvider({"Final answer": Scripted(error=FailureKind.TIMEOUT)})
    verdict = TrajectoryJudge(Decider(fake, "m"), qs, "task_completed").judge_sync(trajectory)
    assert verdict.score is None
    assert not verdict.passed
    assert "timeout" in verdict.explain()


def test_judge_needs_yes_no(root: Path) -> None:
    reviews = load_question_set(root / "questions/reviews.toml")
    with pytest.raises(TypeError):
        TrajectoryJudge(Decider(FakeProvider(), "m"), reviews, "topic")
