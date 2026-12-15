.DEFAULT_GOAL := help
PORT ?= 8000

help:
	@printf '%s\n' 'make install  Set up Python and the libraries' \
		'make data     Generate the customer CSV' \
		'make pipeline    Prepare the data and train the model' \
		'make mlflow-ui  Open the local MLflow UI on port 5001' \
		'make tune  Run the Optuna search (20 trials)' \
		'make register  Register the latest model as challenger' \
		'make promote  Compare and promote the challenger' \
		'make export  Export the champion for serving' \
		'make serve  Run the prediction API locally' \
		'make docker-build  Build the champion image' \
		'make docker-run  Run the champion image locally' \
		'make up  Start the API and monitoring stack' \
		'make down  Stop the monitoring stack'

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

register:
	uv run --extra train python -m churn.registry register

promote:
	uv run --extra train python -m churn.registry promote

export:
	uv run --extra train python -m churn.registry export --alias champion --out models/champion

serve:
	MODEL_PATH=models/champion/model.joblib PREDICTION_LOG=logs/predictions.jsonl uv run uvicorn churn.api:app --reload --port $(PORT)

docker-build:
	docker build --build-arg MODEL_DIR=models/champion -t churn-api:local .

docker-run:
	docker run --rm -p 127.0.0.1:$(PORT):8000 churn-api:local

up:
	mkdir -p logs
	docker compose up --build -d

down:
	docker compose down

.PHONY: help install data pipeline lint format test mlflow-ui tune register promote export serve docker-build docker-run up down
