"""Agreement between two judges on the same items: raw agreement and Cohen's kappa.

Each judge's answer is its predicted key (the most probable one). Kappa corrects raw
agreement for the agreement two judges would reach by chance with the same answer rates:
kappa = (p_o - p_e) / (1 - p_e). It is undefined when both judges give one and the same
answer to every item (p_e = 1); it is then `None`, not a made-up 1.0.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from itertools import groupby

from pydantic import BaseModel, ConfigDict


class PairedAnswer(BaseModel):
    """What judge A and judge B answered for one item; `label` is the fixture's right answer."""

    model_config = ConfigDict(frozen=True)

    item_id: str
    question_id: str
    a: str
    b: str
    confidence_a: float
    confidence_b: float
    label: str

    @property
    def agree(self) -> bool:
        return self.a == self.b


class Agreement(BaseModel):
    model_config = ConfigDict(frozen=True)

    items: int
    agreement: float
    expected_agreement: float
    kappa: float | None
    accuracy_a: float
    accuracy_b: float


class QuestionAgreement(BaseModel):
    model_config = ConfigDict(frozen=True)

    question_id: str
    agreement: Agreement


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> tuple[float, float, float | None]:
    """Observed agreement, chance agreement and kappa for two equally long answer lists."""
    if len(a) != len(b):
        raise ValueError("both judges need an answer for every item")
    if not a:
        raise ValueError("agreement needs at least one item")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    rate_a, rate_b = Counter(a), Counter(b)
    expected = sum(rate_a[k] * rate_b[k] for k in rate_a) / (n * n)
    if expected >= 1.0:
        return observed, expected, None
    return observed, expected, (observed - expected) / (1.0 - expected)


def measure(pairs: Sequence[PairedAnswer], *, pooled: bool = False) -> Agreement:
    """Agreement over `pairs`. `pooled` qualifies each answer by its question, so answer keys
    shared by different questions (two yes/no questions) count as different categories."""

    def key(p: PairedAnswer, answer: str) -> str:
        return f"{p.question_id}:{answer}" if pooled else answer

    observed, expected, kappa = cohen_kappa(
        [key(p, p.a) for p in pairs], [key(p, p.b) for p in pairs]
    )
    return Agreement(
        items=len(pairs),
        agreement=observed,
        expected_agreement=expected,
        kappa=kappa,
        accuracy_a=sum(p.a == p.label for p in pairs) / len(pairs),
        accuracy_b=sum(p.b == p.label for p in pairs) / len(pairs),
    )


def by_question(pairs: Sequence[PairedAnswer]) -> tuple[QuestionAgreement, ...]:
    """One agreement per question, in order of the question ids."""
    ordered = sorted(pairs, key=lambda p: p.question_id)
    return tuple(
        QuestionAgreement(question_id=qid, agreement=measure(list(group)))
        for qid, group in groupby(ordered, key=lambda p: p.question_id)
    )
