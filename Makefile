.DEFAULT_GOAL := help

help:
	@printf '%s\n' 'make install  Set up Python and the libraries' \
		'make data     Generate the customer CSV' \
		'make train    Prepare the data and train the model'

install:
	uv sync

data:
	uv run python -m churn.data --n 5000 --seed 42 --out data/raw/customers.csv

train:
	uv run python -m churn.prepare
	uv run python -m churn.train

.PHONY: help install data train