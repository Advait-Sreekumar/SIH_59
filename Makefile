# PS59 — Antarctic Iceberg Trajectory & Navigation Decision-Support System
# Hackathon Makefile. All targets are offline-capable once artifacts are cached.
# On Windows, run via Git Bash / `make` (or use the equivalent python -m commands).

PYTHON ?= python

.PHONY: help install state build-state train-physics eval ml risk harden route demo test clean

help:
	@echo "PS59 targets:"
	@echo "  make install        - editable install with dev deps"
	@echo "  make build-state    - build canonical State from real data/ -> artifacts/state/"
	@echo "  make train-physics  - fit physics drift baseline + hold-out eval"
	@echo "  make eval           - regenerate validation report (reports/)"
	@echo "  make ml             - train ML residual + uncertainty"
	@echo "  make risk           - build risk map artifact"
	@echo "  make route          - run route planner on demo scenarios"
	@echo "  make demo           - OFFLINE end-to-end demo from cached artifacts (<30s)"
	@echo "  make test           - run test suite"

install:
	$(PYTHON) -m pip install -e ".[dev]"

# Build the canonical State on real data (default demo window; override DAYS/START/END).
build-state:
	$(PYTHON) -m ps59.state.build_real --config config/data_manifest.yaml

state: build-state

train-physics:
	$(PYTHON) -m ps59.physics.train

eval:
	$(PYTHON) -m ps59.eval.report

ml:
	$(PYTHON) -m ps59.ml.train

risk:
	$(PYTHON) -m ps59.risk.build

harden:
	$(PYTHON) -m ps59.risk.harden

route:
	$(PYTHON) -m ps59.route.demo_scenarios

# Offline demo: must run from cached artifacts, no network, cold-start < 30s.
demo:
	$(PYTHON) -m ps59.demo --offline

test:
	$(PYTHON) -m pytest

clean:
	rm -rf artifacts/tmp reports/tmp .pytest_cache
