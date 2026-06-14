PYTHON ?= python3
VENV ?= .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
PYTEST := $(VENV)/bin/pytest
RUFF := $(VENV)/bin/ruff
UVICORN := $(VENV)/bin/uvicorn
PORT ?= 8000

.DEFAULT_GOAL := help

.PHONY: help setup generate-data train test lint run docker-build docker-up clean

help:
	@echo "Targets:"
	@echo "  make setup         Create .venv and install pinned dependencies"
	@echo "  make generate-data Generate synthetic support ticket data"
	@echo "  make train         Train model and write models/ + reports/"
	@echo "  make test          Run pytest suite"
	@echo "  make lint          Run ruff checks"
	@echo "  make run           Run FastAPI service on PORT=$${PORT:-8000}"
	@echo "  make docker-build  Build local Docker image"
	@echo "  make docker-up     Run service with Docker Compose"
	@echo "  make clean         Remove generated local artifacts"

$(PY):
	$(PYTHON) -m venv $(VENV)

$(VENV)/.deps-installed: requirements.txt $(PY)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	touch $(VENV)/.deps-installed

setup: $(VENV)/.deps-installed

generate-data: setup
	$(PY) scripts/generate_data.py

train: setup
	$(PY) -m ml.train

test: setup
	$(PYTEST) -q

lint: setup
	$(RUFF) check app ml tests scripts

run: setup
	$(UVICORN) app.main:app --host 0.0.0.0 --port $(PORT)

docker-build: train
	docker build -f infra/docker/Dockerfile -t mlops-ticket-triage-platform:local .

docker-up: train
	docker compose up --build

clean:
	rm -rf data/generated models reports .pytest_cache .ruff_cache
