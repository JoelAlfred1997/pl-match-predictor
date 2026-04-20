.PHONY: help setup data features train evaluate app test lint format clean

help:
	@echo "make setup      # install package in editable mode with dev deps"
	@echo "make data       # fetch raw data + build processed dataset"
	@echo "make features   # build feature matrix"
	@echo "make train      # run walk-forward training for all models"
	@echo "make evaluate   # regenerate evaluation figures + metrics"
	@echo "make app        # run Streamlit demo"
	@echo "make test       # run pytest"
	@echo "make lint       # ruff + black --check"
	@echo "make format     # ruff --fix + black"

setup:
	python -m pip install -e ".[dev,app]"

data:
	python -m plp.data.fetch_odds
	python -m plp.data.build_dataset

features:
	python -m plp.features.assemble

train:
	python -m plp.train

evaluate:
	python -m plp.evaluate

app:
	streamlit run app/streamlit_app.py

test:
	pytest

lint:
	ruff check src tests
	black --check src tests

format:
	ruff check --fix src tests
	black src tests

clean:
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
