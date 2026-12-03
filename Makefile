# Every target runs without API keys. Real providers: see .env.example.
UV ?= uv
RUN := $(UV) run
export PATH := $(HOME)/go/bin:$(PATH)

.PHONY: install dev lint format typecheck test lock calibrate stats bench numbers-check demo site ink e2e docker clean

install:
	$(UV) sync --all-extras

dev: install
	$(RUN) llm-decide ask "Sturdy, quiet, and easy to clean." --set questions/reviews.toml --question positive

lint:
	$(RUN) ruff format --check .
	$(RUN) ruff check .

format:
	$(RUN) ruff format .
	$(RUN) ruff check --fix .

typecheck:
	$(RUN) pyright

test:
	$(RUN) pytest

lock:
	$(RUN) llm-decide lock questions/*.toml

calibrate:
	$(RUN) llm-decide calibrate fixtures/calibration.jsonl --set questions/reviews.toml \
		--out build/calibration.html --json build/calibration.json

bench:
	$(RUN) python bench/run.py
	$(RUN) python scripts/numbers_table.py

stats:
	$(RUN) python scripts/stats.py
	$(RUN) python scripts/numbers_table.py

numbers-check:
	$(RUN) python scripts/stats.py --out build/stats.fresh.json
	$(RUN) python scripts/numbers_table.py --check --fresh build/stats.fresh.json

demo:
	cd demo && vhs demo.tape && vhs walkthrough.tape

site: calibrate
	$(RUN) python scripts/build_site.py

# Download the shared stylesheet, script and fonts again (never edited in this repo).
ink:
	$(RUN) python scripts/fetch_ink.py

# Drive the built playground in Chromium: needs `make site` and the playwright npm package.
e2e:
	node site/e2e/playground.cjs

docker:
	docker build -t llm-decide:local .

clean:
	rm -rf build dist site/dist .pytest_cache .ruff_cache .coverage
