from __future__ import annotations

import math

import pytest

from llm_decide.application.calibrate import CalibrationRun, with_fitted_temperature
from llm_decide.domain.calibration import Prediction, summarise
from llm_decide.domain.distribution import Distribution, Interval
from llm_decide.domain.outcome import Usage
from llm_decide.domain.temperature import (
    MAX_TEMPERATURE,
    StoredTemperature,
    TemperatureMismatchError,
    TemperatureTable,
    fit_temperature,
    negative_log_likelihood,
    scale_distribution,
    scale_probabilities,
)


def p(yes: float, label: str, i: int = 0) -> Prediction:
    return Prediction(item_id=str(i), probabilities={"yes": yes, "no": 1 - yes}, label=label)


def test_temperature_one_is_identity() -> None:
    probs = {"a": 0.7, "b": 0.2, "c": 0.1}
    assert scale_probabilities(probs, 1.0) == pytest.approx(probs)


def test_high_temperature_softens_and_low_sharpens_without_changing_the_top_key() -> None:
    probs = {"yes": 0.9, "no": 0.1}
    soft, sharp = scale_probabilities(probs, 2.0), scale_probabilities(probs, 0.5)
    assert soft["yes"] == pytest.approx(0.75)  # 3:1 odds is the square root of 9:1
    assert sharp["yes"] == pytest.approx(81 / 82)
    assert max(soft, key=soft.__getitem__) == max(sharp, key=sharp.__getitem__) == "yes"


def test_zero_probability_stays_zero() -> None:
    assert scale_probabilities({"a": 1.0, "b": 0.0}, 3.0) == {"a": 1.0, "b": 0.0}


def test_rejects_non_positive_temperature() -> None:
    with pytest.raises(ValueError, match="positive"):
        scale_probabilities({"a": 1.0}, 0.0)


def test_fit_recovers_a_known_temperature() -> None:
    # A judge that says 0.9 and is right 75% of the time: the best T maps 0.9 to 0.75.
    preds = [p(0.9, "yes", i) for i in range(75)] + [p(0.9, "no", 75 + i) for i in range(25)]
    t = fit_temperature(preds)
    assert t == pytest.approx(math.log(9) / math.log(3), rel=1e-4)  # = 2
    assert scale_probabilities({"yes": 0.9, "no": 0.1}, t)["yes"] == pytest.approx(0.75, abs=1e-4)
    assert negative_log_likelihood(preds, t) < negative_log_likelihood(preds)


def test_fit_sharpens_an_underconfident_judge() -> None:
    preds = [p(0.6, "yes", i) for i in range(10)]
    assert fit_temperature(preds) < 1.0


def test_fit_stays_in_range_when_labels_contradict_every_prediction() -> None:
    preds = [p(0.8, "no", i) for i in range(10)]
    assert fit_temperature(preds) == pytest.approx(MAX_TEMPERATURE, rel=1e-3)


def test_scale_distribution_drops_sampling_intervals() -> None:
    d = Distribution(
        method="sampling",
        probabilities={"yes": 0.8, "no": 0.2},
        coverage=1.0,
        samples=10,
        intervals={"yes": Interval(low=0.5, high=0.9), "no": Interval(low=0.1, high=0.5)},
    )
    scaled = scale_distribution(d, 2.0)
    assert scaled.intervals is None
    assert scaled.samples == 10
    assert scaled.probabilities["yes"] == pytest.approx(2 / 3)


def _run(preds: list[Prediction]) -> CalibrationRun:
    return CalibrationRun(
        question_set="reviews@1.0.0",
        fingerprint="sha256:abc",
        model="m",
        method="logprobs",
        summary=summarise(preds),
        predictions=tuple(preds),
        failures=(),
        usage=Usage(),
    )


def test_fitted_run_reports_before_and_after() -> None:
    preds = [p(0.95, "yes", i) for i in range(6)] + [p(0.95, "no", 6 + i) for i in range(4)]
    run = with_fitted_temperature(_run(preds))
    assert run.temperature is not None
    assert run.temperature.temperature > 1.0
    assert run.temperature.summary.ece < run.summary.ece
    assert run.temperature.summary.accuracy == run.summary.accuracy
    stored = run.stored_temperature()
    assert stored.ece_before == run.summary.ece
    assert stored.fingerprint == "sha256:abc"
    assert stored.nll_after < stored.nll_before


def test_unfitted_run_has_nothing_to_store() -> None:
    with pytest.raises(ValueError, match="no fitted temperature"):
        _run([p(0.9, "yes")]).stored_temperature()


def _stored(fingerprint: str = "sha256:abc", t: float = 1.5) -> StoredTemperature:
    return StoredTemperature(
        temperature=t,
        fingerprint=fingerprint,
        method="logprobs",
        items=10,
        ece_before=0.2,
        ece_after=0.1,
        nll_before=0.7,
        nll_after=0.6,
    )


def test_table_is_keyed_by_set_version_and_model() -> None:
    table = (
        TemperatureTable()
        .with_fit("reviews@1.0.0", "a", _stored(t=1.5))
        .with_fit("reviews@1.0.0", "b", _stored(t=0.8))
        .with_fit("reviews@1.0.0", "a", _stored(t=1.2))
    )
    assert table.lookup("reviews@1.0.0", "sha256:abc", "a").temperature == 1.2
    assert table.lookup("reviews@1.0.0", "sha256:abc", "b").temperature == 0.8
    with pytest.raises(KeyError, match="fit-temperature"):
        table.lookup("reviews@1.1.0", "sha256:abc", "a")


def test_table_refuses_a_temperature_fitted_on_other_questions() -> None:
    table = TemperatureTable().with_fit("reviews@1.0.0", "a", _stored())
    with pytest.raises(TemperatureMismatchError):
        table.lookup("reviews@1.0.0", "sha256:changed", "a")
