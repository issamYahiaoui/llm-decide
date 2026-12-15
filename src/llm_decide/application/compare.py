"""Compare two judges (two question set versions) on the same labelled items.

Both versions run through the same Decider. Only the questions present in both versions are
compared; an item either judge failed on is left out and its failure kept.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from llm_decide.application.calibrate import CalibrationRun, LabelledItem, calibrate
from llm_decide.application.decide import Decider
from llm_decide.domain.agreement import (
    Agreement,
    PairedAnswer,
    QuestionAgreement,
    by_question,
    measure,
)
from llm_decide.domain.question_set import QuestionSet


class ComparisonRun(BaseModel):
    model_config = ConfigDict(frozen=True)

    a: CalibrationRun
    b: CalibrationRun
    overall: Agreement
    questions: tuple[QuestionAgreement, ...]
    pairs: tuple[PairedAnswer, ...]
    skipped_questions: tuple[str, ...]

    @property
    def disagreements(self) -> tuple[PairedAnswer, ...]:
        return tuple(p for p in self.pairs if not p.agree)


def _shared_items(
    a: QuestionSet, b: QuestionSet, fixtures: Sequence[LabelledItem]
) -> tuple[list[LabelledItem], tuple[str, ...]]:
    ids = [f.id for f in fixtures]
    if len(set(ids)) != len(ids):
        raise ValueError("fixture ids must be unique to pair the two judges' answers")
    in_a = {q.id for q in a.questions}
    in_b = {q.id for q in b.questions}
    shared = [f for f in fixtures if f.question_id in in_a and f.question_id in in_b]
    skipped = tuple(sorted({f.question_id for f in fixtures} - (in_a & in_b)))
    if not shared:
        raise ValueError(f"{a.key} and {b.key} share no question used by the fixtures")
    return shared, skipped


def _pairs(
    run_a: CalibrationRun, run_b: CalibrationRun, items: Sequence[LabelledItem]
) -> tuple[PairedAnswer, ...]:
    by_id_b = {p.item_id: p for p in run_b.predictions}
    question_of = {f.id: f.question_id for f in items}
    return tuple(
        PairedAnswer(
            item_id=pa.item_id,
            question_id=question_of[pa.item_id],
            a=pa.predicted,
            b=pb.predicted,
            confidence_a=pa.confidence,
            confidence_b=pb.confidence,
            label=pa.label,
        )
        for pa in run_a.predictions
        if (pb := by_id_b.get(pa.item_id)) is not None
    )


async def compare(
    decider: Decider,
    a: QuestionSet,
    b: QuestionSet,
    fixtures: Sequence[LabelledItem],
    model: str,
) -> ComparisonRun:
    items, skipped = _shared_items(a, b, fixtures)
    run_a, run_b = await asyncio.gather(
        calibrate(decider, a, items, model), calibrate(decider, b, items, model)
    )
    pairs = _pairs(run_a, run_b, items)
    if not pairs:
        raise ValueError("no item was answered by both judges; see the failures")
    return ComparisonRun(
        a=run_a,
        b=run_b,
        overall=measure(pairs, pooled=True),
        questions=by_question(pairs),
        pairs=pairs,
        skipped_questions=skipped,
    )
