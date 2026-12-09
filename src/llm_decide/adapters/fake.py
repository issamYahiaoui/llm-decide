"""A deterministic provider for tests, demos and benchmarks.

Responses are scripted by substring of the user message. Anything unscripted gets a
distribution derived from a hash of the prompt, so the same input always gives the same answer.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import random
import re
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict

from llm_decide.application.ports import (
    Completion,
    CompletionRequest,
    ContinuationScores,
    ProviderError,
    ScoreRequest,
)
from llm_decide.domain.outcome import FailureKind, Usage

_KEYS_LINE = re.compile(r"Valid answer keys: (.+)\.")


class Scripted(BaseModel):
    """What the fake says for a matching prompt.

    - `distribution`: true probability per answer key. Drives both paths: log-probabilities
      are its logs, samples are drawn from it.
    - `text`: a fixed completion (overrides sampling), e.g. to test unparseable answers.
    - `logprobs`: raw first-token alternatives (overrides `distribution` on the logprob path).
    - `label_logprobs`: summed log-probability per option label, for label likelihood scoring
      Every label must be present; a missing one is a provider error.
    - `error`: raise this failure instead of answering.
    """

    model_config = ConfigDict(frozen=True)

    distribution: dict[str, float] | None = None
    text: str | None = None
    logprobs: dict[str, float] | None = None
    label_logprobs: dict[str, float] | None = None
    error: FailureKind | None = None


def _hash_distribution(prompt: str, keys: list[str]) -> dict[str, float]:
    digest = hashlib.sha256(prompt.encode()).digest()
    weights = [1 + digest[i % len(digest)] ** 2 for i in range(len(keys))]
    total = sum(weights)
    return {k: w / total for k, w in zip(keys, weights, strict=True)}


def _tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


class FakeProvider:
    def __init__(
        self,
        script: Mapping[str, Scripted] | None = None,
        *,
        supports_logprobs: bool = True,
        delay_s: float = 0.0,
        name: str = "fake",
    ) -> None:
        self._script = dict(script or {})
        self._supports_logprobs = supports_logprobs
        self._delay_s = delay_s
        self._name = name
        self._draws: dict[str, int] = {}
        self.requests: list[CompletionRequest] = []
        self.score_requests: list[ScoreRequest] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def supports_logprobs(self) -> bool:
        return self._supports_logprobs

    async def complete(self, request: CompletionRequest) -> Completion:
        self.requests.append(request)
        if self._delay_s:
            await asyncio.sleep(self._delay_s)
        user = request.messages[-1].content
        system = request.messages[0].content
        scripted = self._match(user)
        if scripted.error is not None:
            raise ProviderError(scripted.error, f"scripted {scripted.error}")

        keys_match = _KEYS_LINE.search(system)
        keys = [k.strip() for k in keys_match.group(1).split(",")] if keys_match else ["yes", "no"]
        dist = scripted.distribution or _hash_distribution(user, keys)
        usage = Usage(
            requests=1,
            input_tokens=sum(_tokens(m.content) for m in request.messages),
            output_tokens=1,
        )
        if request.top_logprobs is not None and self._supports_logprobs:
            logprobs = scripted.logprobs or {k: math.log(p) for k, p in dist.items() if p > 0}
            top = max(logprobs, key=lambda k: logprobs[k])
            return Completion(text=top, first_token_logprobs=logprobs, usage=usage)
        text = scripted.text if scripted.text is not None else self._sample(user, request, dist)
        return Completion(text=text, usage=usage)

    async def score(self, request: ScoreRequest) -> ContinuationScores:
        """Label likelihood: scripted `label_logprobs`, else a hash of the prompt per label."""
        self.score_requests.append(request)
        if self._delay_s:
            await asyncio.sleep(self._delay_s)
        scripted = self._match(request.prompt)
        if scripted.error is not None:
            raise ProviderError(scripted.error, f"scripted {scripted.error}")
        labels = [c.strip() for c in request.continuations]
        scores = scripted.label_logprobs or {
            k: math.log(p) for k, p in _hash_distribution(request.prompt, labels).items()
        }
        missing = [label for label in labels if label not in scores]
        if missing:
            raise ProviderError(FailureKind.PROVIDER_ERROR, f"no scripted score for {missing}")
        prompt_tokens = _tokens(request.prompt)
        return ContinuationScores(
            logprobs=tuple(scores[label] for label in labels),
            usage=Usage(
                requests=1,
                input_tokens=sum(prompt_tokens + _tokens(c) for c in request.continuations),
            ),
        )

    def _match(self, user: str) -> Scripted:
        for needle, scripted in self._script.items():
            if needle in user:
                return scripted
        return Scripted()

    def _sample(self, user: str, request: CompletionRequest, dist: Mapping[str, float]) -> str:
        if request.seed is not None:
            seed = f"{user}|seed={request.seed}"
        else:
            n = self._draws.get(user, 0)
            self._draws[user] = n + 1
            seed = f"{user}|draw={n}"
        rng = random.Random(seed)
        if request.temperature == 0.0:
            return max(dist, key=lambda k: dist[k])
        return rng.choices(list(dist), weights=list(dist.values()))[0]
