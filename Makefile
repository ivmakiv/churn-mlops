.DEFAULT_GOAL := help

help:
	@printf '%s\n' 'make install  Set up Python and the libraries' \
		'make data     Generate the customer CSV' \
		'make pipeline    Prepare the data and train the model' \
		'make mlflow-ui  Open the local MLflow UI on port 5001' \
		'make tune  Run the Optuna search (20 trials)'

install:
	uv sync --extra train
	uv run pre-commit install

data:
	uv run python -m churn.data --n 5000 --seed 42 --out data/raw/customers.csv

pipeline:
	uv run --extra train dvc repro
	uv run --extra train dvc metrics show


lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest

mlflow-ui:
	uv run --extra train mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

tune:
	uv run --extra train python -m churn.tune --trials 20

.PHONY: help install data pipeline lint format test mlflow-ui tune
