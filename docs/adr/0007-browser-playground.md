# 0007 A browser playground on Pyodide, served from the site itself

Status: accepted, 2026-12-03.

## Context

People should be able to try the library in a browser within seconds, with no install, sign-up
or key. It must run the real code rather than a JavaScript copy of it, must not call a model
(no tokens spent, no key handled), and nothing a visitor types may be stored or sent anywhere.

## Decision

- **Pyodide runs the built wheel.** `scripts/build_playground.py` builds the `llm-decide` wheel
  and loads it, with pydantic and its dependencies, into Pyodide. The page's Python bridge
  (`site/playground/verdict_playground.py`) only parses the form and calls `Decider`.
- **A recorded provider instead of a model.** The visitor edits what a provider would have
  returned: the first token's log-probabilities (JSON) and/or sampled answers. `RecordedProvider`
  implements the `ChatProvider` port and replays them, so prompt rendering, both paths, the auto
  fallback, Wilson intervals and typed failures are the library's own. If sampling is needed and
  no samples were given it fails with `provider_error` rather than inventing answers. The page
  says the presets are hand-written examples, not a model's output.
- **Abstention is a playground rule.** The library returns probabilities; the page abstains when
  the top answer's probability is below the threshold the visitor sets, the same comparison
  `TrajectoryJudge` makes for its pass threshold.
- **Self-hosted, pinned, verified.** The Pyodide runtime comes from its npm tarball, checked
  against the pinned sha512 in `site/playground/runtime.json`. The wheels are the exact versions
  in `uv.lock`, checked against its sha256 hashes, including the `pyemscripten_2026_0_wasm32`
  build of pydantic-core whose ABI matches the runtime. Everything is served from the same
  Worker as the rest of the site: no CDN, no third-party request, about 16 MB on first load.
- **Tested twice.** `tests/unit/test_playground.py` runs every preset and the input errors
  through the bridge under CPython; `site/e2e/playground.cjs` drives the built page in Chromium
  in CI (default example, edited inputs, a preset by keyboard, phone width, theme switch, no
  request leaving the site) and again against the live URL after each deploy.

## Consequences

- No server endpoint, so no rate limit or input-size abuse to handle beyond the bridge's own
  length caps; the only cost is static bandwidth.
- Pyodide's Python version (3.14) is newer than the minimum the library supports, so the
  playground also shows the library runs there.
- Bumping pydantic in `uv.lock` needs a pydantic-core release with a matching Pyodide wheel;
  the site build fails loudly if there is none. Bumping Pyodide means a new pin and integrity.
