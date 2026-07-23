PYTHON ?= python3
VENV ?= .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
PYTEST := $(VENV)/bin/pytest
RUFF := $(VENV)/bin/ruff
UVICORN := $(VENV)/bin/uvicorn
PORT ?= 8000

.DEFAULT_GOAL := help

.PHONY: help setup generate-data train quality-gate routing-review artifact-promotion test lint run docker-build docker-up clean

help:
	@echo "Targets:"
	@echo "  make setup         Create .venv and install pinned dependencies"
	@echo "  make generate-data Generate synthetic support ticket data"
	@echo "  make train         Train model and write models/ + reports/"
	@echo "  make quality-gate  Evaluate labeled tickets and write quality reports"
	@echo "  make routing-review Review unlabeled ticket routing and write reports"
	@echo "  make artifact-promotion Build an auditable model promotion record"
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

quality-gate: train
	$(PY) -m ml.quality_gate \
		--manifest samples/quality_gate_manifest.json \
		--json-output reports/quality_gate_report.json \
		--markdown-output reports/quality_gate_report.md \
		--fail-on-block

routing-review: train
	$(PY) -m ml.routing_review \
		--manifest samples/routing_review_manifest.json \
		--json-output reports/routing_review_report.json \
		--markdown-output reports/routing_review_report.md

artifact-promotion: quality-gate
	$(PY) -m ml.artifact_promotion \
		--manifest samples/artifact_promotion_manifest.json \
		--reference-time 2026-07-23T16:00:00Z \
		--json-output reports/artifact_promotion_report.json \
		--markdown-output reports/artifact_promotion_report.md \
		--fail-on-block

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
