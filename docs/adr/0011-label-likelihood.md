# 0011 Label likelihood through prompt log-probabilities

Status: accepted, 2026-12-09

## Context

The first-token path asks for a one-letter key and reads the top 20 alternatives at one position.
That caps a `one_of` question at 20 options and compares letters, not what the letters stand for:
the model never states `billing dispute`, it states `A`. Servers that run open-weight models can
do better. Given a prompt, vLLM's OpenAI-compatible `/v1/completions` returns the log-probability
of every prompt token when `echo` is on, and with `max_tokens=0` it generates nothing. The sum
over a label's tokens is the probability the model gives that whole label after the question.

llama.cpp's server was checked as well. Its `/v1/completions` rejects `echo` ("Only no echo is
supported"), and `n_probs` covers generated tokens only, so it has no way to score a given text.
Hosted chat APIs (OpenAI chat, Anthropic) do not return prompt log-probabilities either.

## Decision

- A second, optional port, `LabelScorer.score(ScoreRequest) -> ContinuationScores`: a prompt, the
  continuations to score after it, and one summed log-probability per continuation. `ChatProvider`
  is unchanged, so no existing adapter has to fake a capability it lacks.
- `OpenAICompletionsScorer` implements it with the official OpenAI SDK's `completions.create`:
  one request with a list of prompts (the question, then each label with a leading space),
  `echo=True`, `logprobs=1`, `max_tokens=0`. The label's tokens are found from `text_offset`:
  every token that ends after the shared prefix. A token that merges the end of the prefix with
  the start of the label counts with the label. A response without prompt log-probabilities is a
  `provider_error` that says the endpoint must support `echo`.
- `domain.distribution.from_label_logprobs` takes a softmax over the sums in log space (labels can
  sit far below e^-30) and reports `coverage` as the total mass on the labels. There is no length
  normalisation: the sum is the label's probability, which is what calibration and temperature
  scaling expect.
- `DecideOptions.method` gains `likelihood`. `auto` uses it when a scorer is passed to `Decider`
  and otherwise behaves as before. `likelihood` without a scorer is an `invalid_request` failure,
  never an exception.
- `one_of` accepts up to 100 options, keyed A to Z, then AA, AB and so on. The first-token path
  still covers at most 20: `logprobs` with more options is an `invalid_request`, and `auto` samples
  them unless a scorer is configured.
- The fake provider is also a scorer: scripted `label_logprobs`, else a deterministic hash of the
  prompt. The CLI's `--method likelihood` uses it with `--provider fake`, and the Completions
  scorer on the same base URL and key with `--provider openai`.

## Consequences

- Options are compared by their full wording, any number of tokens long, in one request.
- The scoring prompt is plain text without a chat template, as the Completions API takes it. It is
  a different prompt from the chat path's, so a question set calibrated with one method should be
  calibrated again before switching; the method is already recorded in calibration runs and in
  stored temperatures.
- Only servers with echoed prompt log-probabilities can use it. Today that means vLLM; llama.cpp
  and hosted chat APIs keep the first-token and sampling paths.
- Scoring requests are not traced yet. The generic handler wraps `ChatProvider`, and
  `opentelemetry-instrumentation-openai-v2` instruments chat completions and embeddings, not the
  legacy Completions call.
