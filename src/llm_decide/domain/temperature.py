"""Temperature scaling: one fitted number that softens or sharpens a judge's probabilities.

Treat each log-probability as a logit and divide it by a temperature `T`:
`p_i' = p_i ** (1/T) / sum_j p_j ** (1/T)`. `T > 1` softens an overconfident judge, `T < 1`
sharpens an underconfident one, and the predicted key never changes, so accuracy stays the same.

`T` is fitted by minimising the negative log-likelihood of the labels. That loss is convex in
the inverse temperature `1/T`, so a golden-section search over `1/T` finds the minimum without
an optimiser dependency.

A temperature only means something for the question set version, fingerprint and model it was
fitted on, so the table that stores it is keyed by all three.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from llm_decide.domain.calibration import Prediction
from llm_decide.domain.distribution import Distribution

MIN_TEMPERATURE = 0.05
MAX_TEMPERATURE = 20.0
_FLOOR = 1e-12  # a label given probability 0 costs -log(1e-12), not infinity
_GOLDEN = (math.sqrt(5) - 1) / 2


class TemperatureMismatchError(Exception):
    """A stored temperature was fitted on different question content."""


def scale_probabilities(probabilities: Mapping[str, float], temperature: float) -> dict[str, float]:
    """Apply a temperature to a distribution. Keys with probability 0 stay at 0."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    logits = {k: math.log(p) for k, p in probabilities.items() if p > 0}
    if not logits:
        raise ValueError("a distribution needs at least one key with positive probability")
    top = max(logits.values())
    weights = {k: math.exp((v - top) / temperature) for k, v in logits.items()}
    total = sum(weights.values())
    return {k: weights.get(k, 0.0) / total for k in probabilities}


def scale_prediction(prediction: Prediction, temperature: float) -> Prediction:
    return prediction.model_copy(
        update={"probabilities": scale_probabilities(prediction.probabilities, temperature)}
    )


def scale_distribution(distribution: Distribution, temperature: float) -> Distribution:
    """A decision's distribution with a fitted temperature applied.

    Sampling intervals describe the raw sample counts, not the rescaled probabilities, so they
    are dropped.
    """
    return distribution.model_copy(
        update={
            "probabilities": scale_probabilities(distribution.probabilities, temperature),
            "intervals": None,
        }
    )


def negative_log_likelihood(predictions: Sequence[Prediction], temperature: float = 1.0) -> float:
    """Mean `-log p(label)` after scaling; the loss the temperature is fitted on."""
    if not predictions:
        raise ValueError("needs at least one prediction")
    total = 0.0
    for p in predictions:
        scaled = scale_probabilities(p.probabilities, temperature)
        total -= math.log(max(scaled.get(p.label, 0.0), _FLOOR))
    return total / len(predictions)


def fit_temperature(predictions: Sequence[Prediction], tolerance: float = 1e-6) -> float:
    """The temperature in [MIN_TEMPERATURE, MAX_TEMPERATURE] that minimises the label NLL."""

    def loss(inverse: float) -> float:
        return negative_log_likelihood(predictions, 1.0 / inverse)

    low, high = 1.0 / MAX_TEMPERATURE, 1.0 / MIN_TEMPERATURE
    a = high - _GOLDEN * (high - low)
    b = low + _GOLDEN * (high - low)
    loss_a, loss_b = loss(a), loss(b)
    while high - low > tolerance:
        if loss_a <= loss_b:
            high, b, loss_b = b, a, loss_a
            a = high - _GOLDEN * (high - low)
            loss_a = loss(a)
        else:
            low, a, loss_a = a, b, loss_b
            b = low + _GOLDEN * (high - low)
            loss_b = loss(b)
    return 1.0 / ((low + high) / 2)


class StoredTemperature(BaseModel):
    """A fitted temperature and what it was fitted on."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float = Field(gt=0)
    fingerprint: str = Field(description="question set fingerprint at fit time")
    method: str
    items: int = Field(ge=1)
    ece_before: float
    ece_after: float
    nll_before: float
    nll_after: float


class TemperatureTable(BaseModel):
    """`name@version` -> model -> fitted temperature, committed next to the question sets."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sets: dict[str, dict[str, StoredTemperature]] = Field(default_factory=dict)

    def with_fit(self, set_key: str, model: str, fit: StoredTemperature) -> TemperatureTable:
        return TemperatureTable(
            sets={**self.sets, set_key: {**self.sets.get(set_key, {}), model: fit}}
        )

    def lookup(self, set_key: str, fingerprint: str, model: str) -> StoredTemperature:
        """The temperature for this set version and model; raises if missing or stale."""
        stored = self.sets.get(set_key, {}).get(model)
        if stored is None:
            raise KeyError(
                f"no fitted temperature for {set_key} and model {model!r}; "
                "run `llm-decide calibrate --fit-temperature`"
            )
        if stored.fingerprint != fingerprint:
            raise TemperatureMismatchError(
                f"the temperature for {set_key} was fitted on different questions; fit it again"
            )
        return stored
