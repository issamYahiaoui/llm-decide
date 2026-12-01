"""Calibration: does a stated 80% come true 80% of the time?

Uses top-label calibration so it works for every question type: for each item, the
confidence is the probability of the predicted key, and the item counts as correct when the
predicted key equals the label.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field


class Prediction(BaseModel):
    model_config = ConfigDict(frozen=True)

    item_id: str
    probabilities: dict[str, float]
    label: str

    @property
    def predicted(self) -> str:
        return max(self.probabilities, key=lambda k: self.probabilities[k])

    @property
    def confidence(self) -> float:
        return self.probabilities[self.predicted]

    @property
    def correct(self) -> bool:
        return self.predicted == self.label


class Bin(BaseModel):
    model_config = ConfigDict(frozen=True)

    low: float
    high: float
    count: int
    mean_confidence: float | None
    accuracy: float | None


class CalibrationSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    items: int
    accuracy: float
    ece: float = Field(description="expected calibration error, weighted by bin size")
    max_calibration_error: float
    brier: float = Field(description="multi-class Brier score, 0 is perfect, 2 is worst")
    bins: tuple[Bin, ...]


def _brier(p: Prediction) -> float:
    return sum(
        (prob - (1.0 if key == p.label else 0.0)) ** 2 for key, prob in p.probabilities.items()
    )


def summarise(predictions: Sequence[Prediction], n_bins: int = 10) -> CalibrationSummary:
    if not predictions:
        raise ValueError("calibration needs at least one prediction")
    grouped: list[list[Prediction]] = [[] for _ in range(n_bins)]
    for p in predictions:
        grouped[min(int(p.confidence * n_bins), n_bins - 1)].append(p)

    bins: list[Bin] = []
    ece = 0.0
    mce = 0.0
    for i, members in enumerate(grouped):
        low, high = i / n_bins, (i + 1) / n_bins
        if not members:
            bins.append(Bin(low=low, high=high, count=0, mean_confidence=None, accuracy=None))
            continue
        conf = sum(m.confidence for m in members) / len(members)
        acc = sum(m.correct for m in members) / len(members)
        gap = abs(conf - acc)
        ece += gap * len(members) / len(predictions)
        mce = max(mce, gap)
        bins.append(Bin(low=low, high=high, count=len(members), mean_confidence=conf, accuracy=acc))

    return CalibrationSummary(
        items=len(predictions),
        accuracy=sum(p.correct for p in predictions) / len(predictions),
        ece=ece,
        max_calibration_error=mce,
        brier=sum(_brier(p) for p in predictions) / len(predictions),
        bins=tuple(bins),
    )
