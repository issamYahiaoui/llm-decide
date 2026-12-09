"""Typed questions. Each question has a fixed set of answer keys the model must pick from."""

from __future__ import annotations

import string
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# First-token log-probabilities cover at most 20 alternatives per position, so a question with
# more options than this is decided by sampling or by label likelihood instead.
MAX_KEY_OPTIONS = 20
MAX_OPTIONS = 100  # one_of options; label likelihood scores every one of them


class _QuestionBase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    text: str = Field(min_length=1)


class YesNo(_QuestionBase):
    """A yes-or-no question. Keys: `yes`, `no`."""

    kind: Literal["yes_no"] = "yes_no"

    def keys(self) -> tuple[str, ...]:
        return ("yes", "no")

    def labels(self) -> tuple[str, ...]:
        return ("yes", "no")


class OneOf(_QuestionBase):
    """Pick one of N options. Keys are the letters A, B, C..., then AA, AB... past Z."""

    kind: Literal["one_of"] = "one_of"
    options: tuple[str, ...] = Field(min_length=2, max_length=MAX_OPTIONS)

    @model_validator(mode="after")
    def _unique_options(self) -> OneOf:
        if len({o.strip().casefold() for o in self.options}) != len(self.options):
            raise ValueError("options must be unique")
        return self

    def keys(self) -> tuple[str, ...]:
        return tuple(_letters(i) for i in range(len(self.options)))

    def labels(self) -> tuple[str, ...]:
        return self.options


class Scale(_QuestionBase):
    """A score on an integer scale. Keys are single digits, so the scale fits in 0..9."""

    kind: Literal["scale"] = "scale"
    low: int = Field(default=1, ge=0, le=8)
    high: int = Field(default=5, ge=1, le=9)
    low_label: str | None = None
    high_label: str | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Scale:
        if self.high <= self.low:
            raise ValueError("high must be greater than low")
        return self

    def keys(self) -> tuple[str, ...]:
        return tuple(str(v) for v in range(self.low, self.high + 1))

    def labels(self) -> tuple[str, ...]:
        return self.keys()


def _letters(index: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA: spreadsheet column names."""
    name = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        name = string.ascii_uppercase[rest] + name
    return name


Question = Annotated[YesNo | OneOf | Scale, Field(discriminator="kind")]


def label_for(question: YesNo | OneOf | Scale, key: str) -> str:
    """Map an answer key (e.g. `B`) to its human label (e.g. `neutral`)."""
    return dict(zip(question.keys(), question.labels(), strict=True))[key]
