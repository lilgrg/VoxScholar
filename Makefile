.PHONY: install dev test eval lint up down

PYTHON ?= python3
COMPOSE_FILE := docker/docker-compose.yml

install:
	$(PYTHON) -m pip install -e ".[dev]"

dev:
	$(PYTHON) -m uvicorn voxscholar.main:app --host 0.0.0.0 --port 8000 --reload

test:
	$(PYTHON) -m pytest

eval:
	$(PYTHON) -m voxscholar.evals.runner --dataset evals/golden_dataset.json

lint:
	$(PYTHON) -m ruff check src tests

up:
	docker compose -f $(COMPOSE_FILE) up -d --build

down:
	docker compose -f $(COMPOSE_FILE) down
