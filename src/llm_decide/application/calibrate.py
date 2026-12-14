"""Calibration use case: run a labelled fixture set through a Decider and summarise."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from llm_decide.application.decide import Decider, DecisionRequest, ProgressCallback
from llm_decide.domain.calibration import CalibrationSummary, Prediction, summarise
from llm_decide.domain.outcome import Decision, DecisionFailure, QuestionRef, Usage
from llm_decide.domain.question_set import QuestionSet
from llm_decide.domain.temperature import (
    StoredTemperature,
    fit_temperature,
    negative_log_likelihood,
    scale_prediction,
)


class LabelledItem(BaseModel):
    """One labelled item: ask `question_id` about `subject`; the right answer key is `label`."""

    model_config = ConfigDict(frozen=True)

    id: str
    question_id: str
    subject: str
    label: str


class TemperatureFit(BaseModel):
    """A fitted temperature and the same items scored again after applying it."""

    model_config = ConfigDict(frozen=True)

    temperature: float
    nll_before: float
    nll_after: float
    summary: CalibrationSummary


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
    temperature: TemperatureFit | None = None

    def stored_temperature(self) -> StoredTemperature:
        """What to record in the temperature table for this run's set version and model."""
        if self.temperature is None:
            raise ValueError("this run has no fitted temperature")
        return StoredTemperature(
            temperature=self.temperature.temperature,
            fingerprint=self.fingerprint,
            method=self.method,
            items=self.summary.items,
            ece_before=self.summary.ece,
            ece_after=self.temperature.summary.ece,
            nll_before=self.temperature.nll_before,
            nll_after=self.temperature.nll_after,
        )


def with_fitted_temperature(run: CalibrationRun) -> CalibrationRun:
    """Fit a temperature on the run's predictions and score them again with it applied.

    The fit and the second score use the same items, so the "after" numbers are in-sample.
    """
    if not run.predictions:
        raise ValueError("fitting a temperature needs at least one successful prediction")
    t = fit_temperature(run.predictions)
    fit = TemperatureFit(
        temperature=t,
        nll_before=negative_log_likelihood(run.predictions),
        nll_after=negative_log_likelihood(run.predictions, t),
        summary=summarise([scale_prediction(p, t) for p in run.predictions]),
    )
    return run.model_copy(update={"temperature": fit})


async def calibrate(
    decider: Decider,
    qs: QuestionSet,
    fixtures: Sequence[LabelledItem],
    model: str,
    *,
    budget_tokens: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> CalibrationRun:
    """Items the token budget stops come back as `budget_exceeded` failures, not predictions."""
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
    outcomes = await decider.decide_many(
        requests, budget_tokens=budget_tokens, on_progress=on_progress
    )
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
