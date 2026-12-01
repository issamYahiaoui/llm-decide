"""Render a question and its subject into chat messages. Pure string work, no I/O."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from llm_decide.domain.questions import OneOf, Scale, YesNo


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Literal["system", "user"]
    content: str


def _instructions(question: YesNo | OneOf | Scale) -> str:
    keys = ", ".join(question.keys())
    return (
        "You answer a question about the input with a single answer key.\n"
        f"Valid answer keys: {keys}.\n"
        "Reply with the answer key only: no punctuation, no explanation."
    )


def _body(question: YesNo | OneOf | Scale) -> str:
    match question:
        case YesNo():
            return f"Question: {question.text}"
        case OneOf():
            lines = [f"{k}) {o}" for k, o in zip(question.keys(), question.options, strict=True)]
            return f"Question: {question.text}\nOptions:\n" + "\n".join(lines)
        case Scale():
            low = f" ({question.low_label})" if question.low_label else ""
            high = f" ({question.high_label})" if question.high_label else ""
            return (
                f"Question: {question.text}\n"
                f"Answer with an integer from {question.low}{low} to {question.high}{high}."
            )


def render(question: YesNo | OneOf | Scale, subject: str) -> tuple[Message, ...]:
    """Build the system and user messages for one decision."""
    return (
        Message(role="system", content=_instructions(question)),
        Message(role="user", content=f"{_body(question)}\n\nInput:\n{subject}"),
    )
