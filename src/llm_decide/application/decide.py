"""The decide use case: one typed question in, one probability per answer key out."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal
from weakref import WeakKeyDictionary

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, TypeAdapter

from llm_decide.application.ports import (
    ChatProvider,
    Completion,
    CompletionRequest,
    DecisionCache,
    LabelScorer,
    ProviderError,
    ScoreRequest,
)
from llm_decide.domain.batch import BatchProgress, BatchTally
from llm_decide.domain.cache_key import decision_key
from llm_decide.domain.distribution import (
    Distribution,
    from_label_logprobs,
    from_logprobs,
    from_samples,
    parse_answer,
)
from llm_decide.domain.outcome import (
    Decision,
    DecisionFailure,
    FailureKind,
    Outcome,
    QuestionRef,
    Usage,
)
from llm_decide.domain.prompt import continuations, render, render_for_scoring
from llm_decide.domain.question_set import QuestionSet
from llm_decide.domain.questions import MAX_KEY_OPTIONS, OneOf, Scale, YesNo, label_for

AnyQuestion = YesNo | OneOf | Scale
ProgressCallback = Callable[[BatchProgress], None]

_BUDGET: TypeAdapter[int | None] = TypeAdapter(NonNegativeInt | None)


class DecideOptions(BaseModel):
    model_config = ConfigDict(frozen=True)

    method: Literal["auto", "logprobs", "sampling", "likelihood"] = Field(
        default="auto",
        description="auto: label likelihood when a scorer is given, else first-token "
        "log-probabilities when the provider has them, else sampling",
    )
    samples: int = Field(default=20, ge=1, le=1000)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    concurrency: int = Field(default=8, ge=1, description="max provider calls in flight")
    timeout_s: float = Field(default=30.0, gt=0, description="per provider call")
    seed: int | None = Field(default=None, description="base seed; sample i uses seed + i")


class DecisionRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    question: AnyQuestion = Field(discriminator="kind")
    subject: str
    ref: QuestionRef | None = None


class _Failed(Exception):
    def __init__(self, kind: FailureKind, message: str, usage: Usage) -> None:
        super().__init__(message)
        self.kind = kind
        self.usage = usage


class Decider:
    """Runs decisions against a ChatProvider. Methods never raise; failures are values.

    `scorer` is optional: an endpoint that returns prompt log-probabilities (vLLM's Completions
    API with `echo`) can score every option by its full label instead of its first token.

    `cache` is optional too: a successful decision is stored under a key of provider, model,
    prompt, question, question set version and fingerprint, and options; the same request again
    is answered from the cache with no provider call. Failures are never cached.
    """

    def __init__(
        self,
        provider: ChatProvider,
        model: str,
        options: DecideOptions | None = None,
        *,
        scorer: LabelScorer | None = None,
        cache: DecisionCache | None = None,
    ) -> None:
        self._provider = provider
        self._model = model
        self._options = options or DecideOptions()
        self._scorer = scorer
        self._cache = cache
        self._slots: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
            WeakKeyDictionary()
        )

    @property
    def options(self) -> DecideOptions:
        return self._options

    async def decide(
        self, question: AnyQuestion, subject: str, ref: QuestionRef | None = None
    ) -> Outcome:
        return await self._decide(question, subject, ref, None)

    async def _decide(
        self,
        question: AnyQuestion,
        subject: str,
        ref: QuestionRef | None,
        tally: BatchTally | None,
    ) -> Outcome:
        """One decision; with a batch tally, a spent budget stops it before any provider call."""
        ref = ref or QuestionRef(question_id=question.id)
        started = time.perf_counter()
        key = self._cache_key(question, subject, ref) if self._cache else None
        if key is not None and (hit := await self._cached(key)) is not None:
            return hit.model_copy(
                update={
                    "ref": ref,
                    "usage": Usage(),
                    "duration_ms": (time.perf_counter() - started) * 1000,
                    "cached": True,
                }
            )
        if tally is not None and tally.exhausted:
            message = (
                f"the batch token budget of {tally.budget_tokens} was spent "
                f"({tally.tokens} tokens) before this decision started"
            )
            return self._failure(ref, FailureKind.BUDGET_EXCEEDED, message, Usage(), started)
        try:
            distribution, usage = await self._distribution(question, subject)
        except _Failed as failure:
            return self._failure(ref, failure.kind, str(failure), failure.usage, started)
        except Exception as exc:  # the contract is "never raise": map anything left
            return self._failure(ref, FailureKind.UNEXPECTED, repr(exc), Usage(), started)
        answer = distribution.top
        decision = Decision(
            ref=ref,
            model=self._model,
            distribution=distribution,
            answer=answer,
            answer_label=label_for(question, answer),
            usage=usage,
            duration_ms=(time.perf_counter() - started) * 1000,
        )
        if key is not None:
            await self._store(key, decision)
        return decision

    def _cache_key(self, question: AnyQuestion, subject: str, ref: QuestionRef) -> str:
        o = self._options
        return decision_key(
            provider=self._provider.name,
            model=self._model,
            prompt=render(question, subject),
            question=question,
            ref=ref,
            options={
                "method": o.method,
                "samples": o.samples,
                "temperature": o.temperature,
                "seed": o.seed,
                "supports_logprobs": self._provider.supports_logprobs,
                "scorer": self._scorer is not None,
            },
        )

    async def _cached(self, key: str) -> Decision | None:
        cache = self._cache
        if cache is None:
            return None
        try:
            return await asyncio.to_thread(cache.get, key)
        except Exception:  # a broken cache is a miss, never a failed decision
            return None

    async def _store(self, key: str, decision: Decision) -> None:
        cache = self._cache
        if cache is None:
            return
        try:
            await asyncio.to_thread(cache.put, key, decision)
        except Exception:  # an unwritable cache only costs the next run a request
            return

    async def decide_in_set(self, qs: QuestionSet, question_id: str, subject: str) -> Outcome:
        """Decide with a question from a versioned set; the result records set, version, hash."""
        ref = QuestionRef(
            question_id=question_id,
            question_set=qs.name,
            version=qs.version,
            fingerprint=qs.fingerprint,
        )
        try:
            question = qs.get(question_id)
        except KeyError as exc:
            return self._failure(
                ref, FailureKind.INVALID_REQUEST, str(exc), Usage(), time.perf_counter()
            )
        return await self.decide(question, subject, ref)

    async def decide_many(
        self,
        requests: Sequence[DecisionRequest],
        *,
        budget_tokens: int | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> list[Outcome]:
        """Run many decisions concurrently (bounded by `concurrency`), results in input order.

        `budget_tokens` caps input plus output tokens. Once finished decisions have spent it,
        decisions not yet started are not sent: each returns a `DecisionFailure` of kind
        `budget_exceeded`, unless the cache answers it for free. Running decisions finish, and
        at most `concurrency` run at once, so the batch can pass the cap by what they spend.
        A negative budget raises `pydantic.ValidationError` before anything is sent.

        `on_progress` gets a `BatchProgress` after each decision; an exception in it is ignored.
        """
        limit = _BUDGET.validate_python(budget_tokens)
        tally = BatchTally(total=len(requests), budget_tokens=limit)
        gate = None if limit is None else asyncio.Semaphore(self._options.concurrency)

        async def run(r: DecisionRequest) -> Outcome:
            if gate is None:
                outcome = await self._decide(r.question, r.subject, r.ref, None)
                progress = tally.record(outcome)
            else:
                async with gate:  # record before the next decision is let in to check the budget
                    outcome = await self._decide(r.question, r.subject, r.ref, tally)
                    progress = tally.record(outcome)
            if on_progress is not None:
                _notify(on_progress, progress)
            return outcome

        return list(await asyncio.gather(*(run(r) for r in requests)))

    def _failure(
        self, ref: QuestionRef, kind: FailureKind, message: str, usage: Usage, started: float
    ) -> DecisionFailure:
        return DecisionFailure(
            ref=ref,
            model=self._model,
            kind=kind,
            message=message,
            usage=usage,
            duration_ms=(time.perf_counter() - started) * 1000,
        )

    async def _distribution(
        self, question: AnyQuestion, subject: str
    ) -> tuple[Distribution, Usage]:
        method = self._options.method
        if method == "likelihood" or (method == "auto" and self._scorer is not None):
            return await self._by_likelihood(question, subject)
        too_many_keys = len(question.keys()) > MAX_KEY_OPTIONS
        if method == "logprobs" and too_many_keys:
            raise _Failed(
                FailureKind.INVALID_REQUEST,
                f"log-probabilities cover at most {MAX_KEY_OPTIONS} options; "
                "use method likelihood or sampling",
                Usage(),
            )
        if method == "sampling" or (
            method == "auto" and (too_many_keys or not self._provider.supports_logprobs)
        ):
            return await self._by_sampling(question, subject, Usage())
        dist, usage = await self._by_logprobs(question, subject)
        if dist is not None:
            return dist, usage
        if method == "logprobs":
            raise _Failed(
                FailureKind.NO_VALID_ANSWER,
                "no log-probabilities on a valid answer key in the response",
                usage,
            )
        return await self._by_sampling(question, subject, usage)

    async def _call(self, request: CompletionRequest) -> Completion:
        return await self._bounded(lambda: self._provider.complete(request))

    async def _bounded[T](self, call: Callable[[], Awaitable[T]]) -> T:
        """Run one provider call within the concurrency limit and the per-call timeout."""
        loop = asyncio.get_running_loop()
        slots = self._slots.get(loop)
        if slots is None:  # one semaphore per event loop, so sync wrappers can reuse a Decider
            slots = self._slots[loop] = asyncio.Semaphore(self._options.concurrency)
        async with slots:
            try:
                async with asyncio.timeout(self._options.timeout_s):
                    return await call()
            except TimeoutError as exc:
                raise ProviderError(
                    FailureKind.TIMEOUT, f"no response within {self._options.timeout_s}s"
                ) from exc

    async def _by_likelihood(
        self, question: AnyQuestion, subject: str
    ) -> tuple[Distribution, Usage]:
        scorer = self._scorer
        if scorer is None:
            raise _Failed(
                FailureKind.INVALID_REQUEST,
                "method likelihood needs a label scorer: an endpoint with prompt log-probabilities",
                Usage(),
            )
        request = ScoreRequest(
            model=self._model,
            prompt=render_for_scoring(question, subject),
            continuations=continuations(question),
        )
        try:
            scores = await self._bounded(lambda: scorer.score(request))
        except ProviderError as exc:
            raise _Failed(exc.kind, str(exc), Usage(requests=1)) from exc
        try:
            return from_label_logprobs(scores.logprobs, question.keys()), scores.usage
        except ValueError as exc:
            raise _Failed(FailureKind.NO_VALID_ANSWER, str(exc), scores.usage) from exc

    async def _by_logprobs(
        self, question: AnyQuestion, subject: str
    ) -> tuple[Distribution | None, Usage]:
        request = CompletionRequest(
            model=self._model,
            messages=render(question, subject),
            max_tokens=1,
            temperature=0.0,
            top_logprobs=20,
            seed=self._options.seed,
        )
        try:
            completion = await self._call(request)
        except ProviderError as exc:
            raise _Failed(exc.kind, str(exc), Usage(requests=1)) from exc
        if not completion.first_token_logprobs:
            return None, completion.usage
        return from_logprobs(completion.first_token_logprobs, question.keys()), completion.usage

    async def _by_sampling(
        self, question: AnyQuestion, subject: str, usage: Usage
    ) -> tuple[Distribution, Usage]:
        messages = render(question, subject)
        seed = self._options.seed

        def request(i: int) -> CompletionRequest:
            return CompletionRequest(
                model=self._model,
                messages=messages,
                max_tokens=3,
                temperature=self._options.temperature,
                seed=None if seed is None else seed + i,
            )

        results = await asyncio.gather(
            *(self._call(request(i)) for i in range(self._options.samples)),
            return_exceptions=True,
        )
        answers: list[str | None] = []
        errors: list[ProviderError] = []
        for result in results:
            if isinstance(result, ProviderError):
                errors.append(result)
                usage = usage + Usage(requests=1)
            elif isinstance(result, Completion):
                answers.append(parse_answer(result.text, question.keys()))
                usage = usage + result.usage
            else:
                raise result
        dist = from_samples(answers, question.keys())
        if dist is not None:
            return dist, usage
        if errors:
            raise _Failed(errors[0].kind, f"all {len(errors)} samples failed: {errors[0]}", usage)
        raise _Failed(
            FailureKind.NO_VALID_ANSWER,
            f"none of {len(answers)} samples was a valid answer key",
            usage,
        )


def _notify(callback: ProgressCallback, progress: BatchProgress) -> None:
    try:
        callback(progress)
    except Exception:  # a broken progress display must not lose the batch's results
        return
