# 0012 A pytest plugin for judging trajectories

Status: accepted, 2026-12-10

## Context

`TrajectoryJudge` already returns a verdict with `passed` and `explain()`, but a test suite that
judges agent runs has to build a provider, load and verify a question set, call `judge_sync`, and
format its own assertion message in every project. A bare `assert verdict.passed` fails with
`assert False`, which says nothing about what the judge saw or how sure it was. The calls also
break inside async tests, because `asyncio.run` refuses to start inside a running loop.

## Decision

- A plugin module, `llm_decide.pytest_plugin`, registered under the `pytest11` entry point, so
  installing the package is enough. pytest stays a development dependency: the module is only
  imported by pytest itself.
- The assertion is a fixture, `assert_judged(trajectory, question_id, threshold=0.5)`, rather than
  a module-level function. A fixture gets the configured decider and question set and the current
  test item without global state, and pytest users already know how to override fixtures.
- Configuration follows the rest of the project: the question set and an optional lock file come
  from ini options (`llm_decide_question_set`, `llm_decide_lock`) or `--llm-decide-question-set`;
  the provider and model come from `LLM_DECIDE_*` through the same settings as the CLI. The
  provider factory moved from `cli.py` to `wiring.py` so both transports share it.
- A failed judgement raises `JudgeAssertionError`, a subclass of `AssertionError`, with one fact
  per line: question set version and question, P(yes) against the threshold, method (with sample
  count and Wilson interval when sampled), model, a trajectory summary and the final answer. The
  fixture hides its own frame, so the traceback points at the test line.
- A `DecisionFailure` fails the test as "judge could not decide". Passing on an unknown score
  would make a flaky provider look like a working agent.
- Inside a running event loop the judge runs on a worker thread with its own loop, so the same
  call works in sync and async tests.
- Each verdict is appended to `item.user_properties` and counted in a terminal summary section.

## Consequences

- With `llm-decide` installed, every pytest run in that environment loads the plugin and imports
  the package (pydantic, pydantic-settings). Its fixtures do nothing until a test asks for them.
- The default decider is the fake, which gives a deterministic but meaningless score. Real
  judgements need `LLM_DECIDE_PROVIDER` and a key, or an overridden `llm_decide_decider`.
- In an async test the judge call blocks that test's loop while it runs. Tests are sequential, so
  this costs nothing extra, but concurrent judging belongs in `Decider.decide_many`.
- This repository's own suite runs with `-p no:llm_decide`: an autoloaded plugin imports the
  package before pytest-cov starts, which would hide most of it from the coverage report. The
  plugin tests load it through the entry point inside `pytester` runs instead.
