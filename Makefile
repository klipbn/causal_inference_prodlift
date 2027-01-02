TEST_JOBS ?= 4
EVIDENCE_DIR ?= build/evidence
# Simulations run side by side, one linear algebra thread each.
PARALLEL = -n $(TEST_JOBS) --dist worksteal
ONE_THREAD = OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

.PHONY: check golden coverage-quick coverage build public

check:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked mypy
	uv run --locked --group reference pytest -q -n $(TEST_JOBS) --dist loadfile --ignore=tests/golden --ignore=tests/coverage -m "not slow and not sql"

golden:
	PRODLIFT_EVIDENCE=$(EVIDENCE_DIR)/golden.json uv run --locked --group reference python -m pytest -p tools.collect_evidence -q tests/golden

coverage-quick:
	PRODLIFT_RUNS=300 $(ONE_THREAD) uv run --locked --group reference pytest -q $(PARALLEL) tests/sim/test_coverage.py tests/coverage

coverage:
	PRODLIFT_RUNS=2000 $(ONE_THREAD) PRODLIFT_EVIDENCE=$(EVIDENCE_DIR)/coverage.json uv run --locked --group reference python -m pytest -p tools.collect_evidence -q $(PARALLEL) tests/sim/test_coverage.py tests/coverage

.PHONY: evidence
evidence:
	uv run --locked python tools/build_evidence.py

build:
	uv build --clear
	uvx twine check --strict dist/*
	uv run --locked python tests/test_package.py dist

public:
	uv run --locked python tools/check_public.py

.PHONY: docs
docs:
	uv sync --locked --python 3.14 --group docs --group reference --group sql
	.venv/bin/sphinx-build -W --keep-going -E -b html -d build/docs/cache docs build/docs/html
	.venv/bin/python -m pytest -q tests/check_docs_map.py
	.venv/bin/sphinx-build -W --keep-going -b linkcheck -d build/docs/cache docs build/docs/links

.PHONY: audit
audit:
	PRODLIFT_REQUIRE_DATA=1 uv run --locked --group reference python -m pytest -q -s tests/audit/test_blind.py
