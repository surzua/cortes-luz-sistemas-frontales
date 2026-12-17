.PHONY: setup data train bundle test lint app clean

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff

setup:
	python3 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

data:
	$(PYTHON) -m src.data.fetch
	$(PYTHON) -m src.data.clean

train:
	$(PYTHON) -m src.models.train
	$(PYTHON) -m src.models.evaluate
	$(PYTHON) -m src.app.build_bundle

bundle:
	$(PYTHON) -m src.app.build_bundle

test:
	$(PYTEST) -q

lint:
	$(RUFF) check src tests

app:
	$(PYTHON) -m http.server 8000 --directory app

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache
