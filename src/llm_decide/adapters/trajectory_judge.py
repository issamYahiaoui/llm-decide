"""Judge adapter for `agent-trajectory-evals` (contract C1).

Validates a C1 trajectory with its own Pydantic model (no import from the sibling repo),
renders it as compact text, and asks a versioned yes/no question about it.

    judge = TrajectoryJudge(decider, question_set, "task_completed", threshold=0.7)
    verdict = judge.judge_sync(trajectory_dict)
    assert verdict.passed, verdict.explain()
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from llm_decide.application.decide import Decider
from llm_decide.domain.outcome import Decision, Outcome
from llm_decide.domain.question_set import QuestionSet
from llm_decide.domain.questions import YesNo

_MAX_RESULT_CHARS = 400


class TrajectoryStep(BaseModel):
    model_config = ConfigDict(extra="allow")

    index: int
    type: str
    name: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    error: str | None = None
    duration_ms: float | None = None


class TrajectoryUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0


class Trajectory(BaseModel):
    """C1 trajectory, schema_version 1."""

    model_config = ConfigDict(extra="allow")

    schema_version: Literal["1"]
    run_id: str
    task_id: str
    harness: str
    model: str
    steps: list[TrajectoryStep]
    final_answer: str
    stop_reason: Literal["completed", "step_limit", "timeout", "error"]
    usage: TrajectoryUsage = Field(default_factory=TrajectoryUsage)
    duration_ms: float = 0


def _clip(value: object) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= _MAX_RESULT_CHARS else text[:_MAX_RESULT_CHARS] + "…"


def render_trajectory(t: Trajectory) -> str:
    lines = [f"Task: {t.task_id}", f"Stop reason: {t.stop_reason}", "Steps:"]
    for s in t.steps:
        head = f"{s.index}. {s.type}" + (f" {s.name}" if s.name else "")
        lines.append(f"{head} args={_clip(s.arguments)}")
        lines.append(f"   error: {s.error}" if s.error else f"   result: {_clip(s.result)}")
    lines.append(f"Final answer: {t.final_answer}")
    return "\n".join(lines)


class JudgeVerdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    score: float | None = Field(description="P(yes), or None when the judge failed")
    passed: bool
    threshold: float
    outcome: Outcome

    def explain(self) -> str:
        o = self.outcome
        if isinstance(o, Decision):
            return (
                f"P(yes)={self.score:.3f} threshold={self.threshold} "
                f"via {o.distribution.method} ({o.ref.question_set}@{o.ref.version})"
            )
        return f"judge failed: {o.kind.value}: {o.message}"


class TrajectoryJudge:
    def __init__(
        self, decider: Decider, question_set: QuestionSet, question_id: str, threshold: float = 0.5
    ) -> None:
        question = question_set.get(question_id)
        if not isinstance(question, YesNo):
            raise TypeError("a trajectory judge asks a yes_no question")
        self._decider = decider
        self._qs = question_set
        self._question_id = question_id
        self._threshold = threshold

    async def judge(self, trajectory: Trajectory | dict[str, Any]) -> JudgeVerdict:
        t = (
            trajectory
            if isinstance(trajectory, Trajectory)
            else Trajectory.model_validate(trajectory)
        )
        outcome = await self._decider.decide_in_set(
            self._qs, self._question_id, render_trajectory(t)
        )
        score = outcome.distribution.p("yes") if isinstance(outcome, Decision) else None
        return JudgeVerdict(
            score=score,
            passed=score is not None and score >= self._threshold,
            threshold=self._threshold,
            outcome=outcome,
        )

    def judge_sync(self, trajectory: Trajectory | dict[str, Any]) -> JudgeVerdict:
        """For plain pytest tests. Do not call from inside a running event loop."""
        return asyncio.run(self.judge(trajectory))
