SHELL := /bin/bash
PYTHON ?= python
CONFIG ?=
SEED ?= 20261118
OUT ?= results/local/run.json
GATE1_CONFIG ?= experiments/harness/configs/gate1_repro.json

.PHONY: experiment test gate1

experiment:
	@if [ -z "$(CONFIG)" ]; then echo "usage: make experiment CONFIG=path/to/config.json SEED=20261118 OUT=results/local/run.json"; exit 2; fi
	$(PYTHON) -m experiments.harness.cli train --config $(CONFIG) --seed $(SEED) --output $(OUT)

test:
	$(PYTHON) -m pytest -q experiments/harness

gate1:
	mkdir -p results/local
	$(PYTHON) -m experiments.harness.cli train --config $(GATE1_CONFIG) --seed 20261118 --output results/local/a1.json
	$(PYTHON) -m experiments.harness.cli train --config $(GATE1_CONFIG) --seed 20261118 --output results/local/a2.json
	$(PYTHON) -m experiments.harness.cli train --config $(GATE1_CONFIG) --seed 20261119 --output results/local/b.json
	$(PYTHON) -m experiments.harness.cli verify --a1 results/local/a1.json --a2 results/local/a2.json --b results/local/b.json --out results/local/verdict.json
