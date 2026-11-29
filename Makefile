export PYTHONPATH := $(CURDIR)/src
RUN := uv run

.PHONY: help setup test test-all lint format benchmark benchmark-quick triage spatial interpret \
        figures notebooks all clean-results

help:
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

setup:  ## install dependencies (macOS also needs `brew install libomp`)
	uv sync --all-extras

test:  ## fast tests (synthetic data)
	$(RUN) pytest -m "not slow"

test-all:  ## all tests incl. real-data checks
	$(RUN) pytest

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .

format:
	$(RUN) ruff format .
	$(RUN) ruff check --fix .

benchmark:  ## tuning + CV + holdout (~1.5 h)
	$(RUN) python scripts/run_benchmark.py

benchmark-quick:  ## no tuning
	$(RUN) python scripts/run_benchmark.py --no-tune

triage:
	$(RUN) python scripts/run_triage.py

spatial:  ## ~35 min
	$(RUN) python scripts/run_spatial.py

interpret:  ## SHAP, ~1.7 h
	$(RUN) python scripts/run_interpret.py

figures:
	$(RUN) python scripts/make_figures.py

notebooks:
	$(RUN) jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

all: benchmark triage spatial interpret figures notebooks  ## everything (~4 h)

clean-results:
	rm -rf results/metrics/* results/figures/* artifacts/*
