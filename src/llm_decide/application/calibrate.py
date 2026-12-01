"""Calibration use case: run a labelled fixture set through a Decider and summarise."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from llm_decide.application.decide import Decider, DecisionRequest
from llm_decide.domain.calibration import CalibrationSummary, Prediction, summarise
from llm_decide.domain.outcome import Decision, DecisionFailure, QuestionRef, Usage
from llm_decide.domain.question_set import QuestionSet


class LabelledItem(BaseModel):
    """One labelled item: ask `question_id` about `subject`; the right answer key is `label`."""

    model_config = ConfigDict(frozen=True)

    id: str
    question_id: str
    subject: str
    label: str


class CalibrationRun(BaseModel):
    model_config = ConfigDict(frozen=True)

    question_set: str
    fingerprint: str
    model: str
    method: str
    summary: CalibrationSummary
    predictions: tuple[Prediction, ...]
    failures: tuple[DecisionFailure, ...]
    usage: Usage


async def calibrate(
    decider: Decider, qs: QuestionSet, fixtures: Sequence[LabelledItem], model: str
) -> CalibrationRun:
    requests = [
        DecisionRequest(
            question=qs.get(f.question_id),
            subject=f.subject,
            ref=QuestionRef(
                question_id=f.question_id,
                question_set=qs.name,
                version=qs.version,
                fingerprint=qs.fingerprint,
            ),
        )
        for f in fixtures
    ]
    outcomes = await decider.decide_many(requests)
    predictions: list[Prediction] = []
    failures: list[DecisionFailure] = []
    usage = Usage()
    methods: set[str] = set()
    for fixture, outcome in zip(fixtures, outcomes, strict=True):
        usage = usage + outcome.usage
        if isinstance(outcome, Decision):
            methods.add(outcome.distribution.method)
            predictions.append(
                Prediction(
                    item_id=fixture.id,
                    probabilities=outcome.distribution.probabilities,
                    label=fixture.label,
                )
            )
        else:
            failures.append(outcome)
    return CalibrationRun(
        question_set=qs.key,
        fingerprint=qs.fingerprint,
        model=model,
        method="+".join(sorted(methods)) or "none",
        summary=summarise(predictions),
        predictions=tuple(predictions),
        failures=tuple(failures),
        usage=usage,
    )
