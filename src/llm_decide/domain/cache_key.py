"""The key a decision is cached under. Pure: a hash of everything that shapes the answer.

Two calls share a key only when they would send the same prompt to the same provider and model,
with the same question content, the same question set version and fingerprint, and the same
decision options. Changing any of them misses the cache instead of returning a stale answer.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence

from llm_decide.domain.outcome import QuestionRef
from llm_decide.domain.prompt import Message
from llm_decide.domain.questions import OneOf, Scale, YesNo

# Bump when the stored format or the meaning of a key changes, so old entries are never read.
KEY_FORMAT = 1


def decision_key(
    *,
    provider: str,
    model: str,
    prompt: Sequence[Message],
    question: YesNo | OneOf | Scale,
    ref: QuestionRef,
    options: Mapping[str, object],
) -> str:
    """A hex SHA-256 over a canonical JSON of the request that produced a decision."""
    canonical = json.dumps(
        {
            "format": KEY_FORMAT,
            "provider": provider,
            "model": model,
            "prompt": [m.model_dump(mode="json") for m in prompt],
            "question": question.model_dump(mode="json"),
            "question_set": ref.question_set,
            "version": ref.version,
            "fingerprint": ref.fingerprint,
            "options": dict(options),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()
