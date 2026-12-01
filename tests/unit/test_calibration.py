from __future__ import annotations

import pytest

from llm_decide.domain.calibration import Prediction, summarise


def p(yes: float, label: str, i: int = 0) -> Prediction:
    return Prediction(item_id=str(i), probabilities={"yes": yes, "no": 1 - yes}, label=label)


def test_perfectly_calibrated_bin() -> None:
    preds = [p(0.75, "yes", i) for i in range(3)] + [p(0.75, "no", 3)]
    s = summarise(preds)
    assert s.ece == pytest.approx(0.0)
    assert s.accuracy == pytest.approx(0.75)


def test_overconfident_set() -> None:
    preds = [p(0.95, "yes", 0), p(0.95, "no", 1)]
    s = summarise(preds)
    assert s.ece == pytest.approx(0.45)
    assert s.max_calibration_error == pytest.approx(0.45)
    assert s.brier == pytest.approx(((0.05**2) * 2 + (0.95**2) * 2) / 2)
    assert [b.count for b in s.bins if b.count] == [2]


def test_empty_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one"):
        summarise([])
