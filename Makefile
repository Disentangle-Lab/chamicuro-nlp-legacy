.PHONY: setup db splits cldf parquet probe test clean

PYTHON ?= python
VENV ?= .venv
ifeq ($(OS),Windows_NT)
	VENV_BIN := $(VENV)/Scripts
else
	VENV_BIN := $(VENV)/bin
endif

setup:
	$(PYTHON) -m venv $(VENV)
	$(VENV_BIN)/pip install --upgrade pip
	$(VENV_BIN)/pip install -e ".[dev]"

db:
	$(VENV_BIN)/python -m src.database.build_db

splits:
	$(VENV_BIN)/python -m src.evaluation.splits_and_stats

cldf:
	$(VENV_BIN)/python -m src.dataset.build_cldf

parquet:
	$(VENV_BIN)/python -m src.dataset.build_parquet

probe:
	$(VENV_BIN)/python -m src.evaluation.tokenization_probe

test:
	$(VENV_BIN)/pytest

clean:
	rm -rf data/database/* data/processed/* .pytest_cache
