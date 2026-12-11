# 0013 A disk cache for decisions

Status: accepted, 2026-12-11

## Context

Re-running a calibration after changing only the report, or re-running an eval suite after
changing one test, sends every request again. With a real provider that costs money and minutes,
and with sampling it costs twenty requests per item. Users asked to pay once for an identical
question.

## Decision

- An optional `DecisionCache` port (`get(key)`, `put(key, decision)`) passed to `Decider` as
  `cache=`. No cache is the default, so existing behaviour does not change.
- The cache stores whole successful `Decision`s, not provider responses. A sampled decision is
  twenty requests with identical bodies when no seed is set; a request-level cache would answer
  all twenty with one stored completion and collapse the distribution to one point.
- The key is a SHA-256 over a canonical JSON of the provider name, model, rendered prompt,
  question content, question set name, version and fingerprint, and the options that change the
  result (method, sample count, temperature, seed, whether log-probabilities and a label scorer
  are available). Concurrency and timeout are left out because they do not change an answer. A
  format number in the key retires old entries if the stored shape changes.
- Bumping a question set version, or editing a question, therefore misses the cache. This is the
  same promise the question set lock makes: history is never rewritten silently.
- Failures are never cached: a timeout or rate limit is worth retrying.
- A hit returns the stored decision with `cached=True`, zero usage, its own duration, and the
  caller's `QuestionRef`. The CLI prints "from cache"; a calibration report's request count shows
  how much was reused.
- `DiskCache` is standard library only: one JSON file per key under a two-character fan-out
  directory, written to a temporary file and renamed into place, so a crash or two concurrent runs
  never leave a half-written entry. Keys must be lowercase hex, which keeps paths inside the
  directory. An unreadable or invalid file is a miss.
- A cache that raises on read or write never fails a decision; the call goes to the provider and
  the result is returned uncached.
- The CLI and the pytest plugin read `LLM_DECIDE_CACHE_DIR`; the CLI also takes `--cache DIR` and
  `--no-cache`.

## Consequences

- An unseeded sampled decision is not reproducible from the provider, but it is from the cache: a
  second run returns the first run's samples. Delete the directory, or pass `--no-cache`, to draw
  again.
- The cache has no expiry or size limit. Entries are a few hundred bytes; removing the directory
  is the way to clear it.
- A model alias that a provider re-points (for example a "latest" name) keeps returning the old
  answers until the cache is cleared, because the key only sees the name.
- Subject text is not written to disk: the file name is a hash, and the entry holds the decision
  and its question reference only.
