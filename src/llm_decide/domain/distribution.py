"""Turn token log-probabilities or repeated samples into a probability per answer key."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Method = Literal["logprobs", "sampling", "likelihood"]
WILSON_Z_95 = 1.959963984540054


class Interval(BaseModel):
    model_config = ConfigDict(frozen=True)

    low: float = Field(ge=0.0, le=1.0)
    high: float = Field(ge=0.0, le=1.0)


class Distribution(BaseModel):
    """A probability for every answer key, plus how it was obtained."""

    model_config = ConfigDict(frozen=True)

    method: Method
    probabilities: dict[str, float]
    coverage: float = Field(
        ge=0.0,
        le=1.0,
        description="logprobs: probability mass the model put on valid keys before "
        "renormalising. sampling: share of samples that parsed to a valid key. "
        "likelihood: probability mass the model put on the full option labels.",
    )
    samples: int | None = Field(default=None, description="valid samples (sampling only)")
    intervals: dict[str, Interval] | None = Field(
        default=None, description="95% Wilson score interval per key (sampling only)"
    )

    @property
    def top(self) -> str:
        """The most likely key. Ties resolve to the key listed first."""
        return max(self.probabilities, key=lambda k: self.probabilities[k])

    def p(self, key: str) -> float:
        return self.probabilities[key]

    def expected(self) -> float:
        """Expected value for numeric keys (scale questions)."""
        return sum(int(k) * p for k, p in self.probabilities.items())


def normalise_token(token: str) -> str:
    """Tokens often carry a leading space or different case: ` Yes` should match `yes`."""
    return token.strip().strip(".,:;!\"'()").casefold()


def from_logprobs(alternatives: Mapping[str, float], keys: Sequence[str]) -> Distribution | None:
    """Sum the probability of every alternative token that maps to a key, then renormalise.

    Returns None when no alternative maps to a valid key.
    """
    lookup = {normalise_token(k): k for k in keys}
    mass: dict[str, float] = dict.fromkeys(keys, 0.0)
    for token, logprob in alternatives.items():
        key = lookup.get(normalise_token(token))
        if key is not None:
            mass[key] += math.exp(logprob)
    total = sum(mass.values())
    if total <= 0.0:
        return None
    return Distribution(
        method="logprobs",
        probabilities={k: v / total for k, v in mass.items()},
        coverage=min(total, 1.0),
    )


def from_label_logprobs(label_logprobs: Sequence[float], keys: Sequence[str]) -> Distribution:
    """Softmax over the summed log-probability of each option's full label, in key order.

    The sum is the probability of the whole label, so a long label is not favoured or penalised
    beyond what the model assigns to it. Computed in log space: labels can sit far below e^-30.
    """
    if len(label_logprobs) != len(keys):
        raise ValueError(f"{len(label_logprobs)} label scores for {len(keys)} keys")
    if not all(math.isfinite(lp) for lp in label_logprobs):
        raise ValueError("label log-probabilities must be finite")
    peak = max(label_logprobs)
    weights = [math.exp(lp - peak) for lp in label_logprobs]
    total = sum(weights)
    log_mass = peak + math.log(total)
    return Distribution(
        method="likelihood",
        probabilities={k: w / total for k, w in zip(keys, weights, strict=True)},
        coverage=min(math.exp(log_mass), 1.0),
    )


def parse_answer(text: str, keys: Sequence[str]) -> str | None:
    """Read the answer key from a sampled completion. The first word must be a key."""
    words = text.split()
    if not words:
        return None
    lookup = {normalise_token(k): k for k in keys}
    return lookup.get(normalise_token(words[0]))


def wilson_interval(successes: int, n: int, z: float = WILSON_Z_95) -> Interval:
    if n == 0:
        return Interval(low=0.0, high=1.0)
    phat = successes / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return Interval(low=max(0.0, centre - half), high=min(1.0, centre + half))


def from_samples(answers: Iterable[str | None], keys: Sequence[str]) -> Distribution | None:
    """Count parsed answers. Unparseable samples lower `coverage` but not the probabilities."""
    answers = list(answers)
    valid = [a for a in answers if a is not None]
    if not valid:
        return None
    counts = Counter(valid)
    n = len(valid)
    return Distribution(
        method="sampling",
        probabilities={k: counts[k] / n for k in keys},
        coverage=n / len(answers),
        samples=n,
        intervals={k: wilson_interval(counts[k], n) for k in keys},
    )
