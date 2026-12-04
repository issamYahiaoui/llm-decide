# The CLI in a container: `docker run --rm llm-decide ask "..." --yes-no "..."`
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra openai --extra anthropic --extra otel
COPY src ./src
# non-editable: the runtime stage copies only the venv, not src/
RUN uv sync --frozen --no-dev --no-editable --extra openai --extra anthropic --extra otel

FROM python:3.12-slim
RUN useradd --create-home verdict
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY questions ./questions
COPY fixtures ./fixtures
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER verdict
ENTRYPOINT ["llm-decide"]
CMD ["calibrate", "fixtures/calibration.jsonl", "--set", "questions/reviews.toml"]
