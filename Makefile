SHELL := /usr/bin/env bash
PYTHON ?= python3
VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.PHONY: help setup env openbao clone-openbao prepare-openbao documents-check \
	download-models download-rag-models qdrant-up qdrant-down index retrieve \
	retrieval-report run-without-rag run-with-rag combine-without-rag \
	combine-with-rag stop check clean-generated

help:
	@echo "Available targets:"
	@echo "  make setup               Create .venv and install dependencies"
	@echo "  make env                 Collect server environment logs"
	@echo "  make openbao             Clone OpenBao and prepare documentation"
	@echo "  make documents-check     Validate RAG document corpus"
	@echo "  make download-models     Download generation models"
	@echo "  make download-rag-models Download embedding and reranker models"
	@echo "  make qdrant-up           Start local Qdrant"
	@echo "  make index               Build Qdrant indexes"
	@echo "  make retrieve            Build shared retrieval cache"
	@echo "  make run-without-rag     Run both models without RAG"
	@echo "  make run-with-rag        Run both models with RAG"
	@echo "  make stop                Stop vLLM and Qdrant"
	@echo "  make clean-generated     Remove generated local artifacts"

setup:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

env:
	./scripts/collect_environment.sh

clone-openbao:
	./scripts/clone_openbao.sh

prepare-openbao:
	$(PY) scripts/prepare_openbao_documents.py

openbao: clone-openbao prepare-openbao

documents-check:
	$(PY) scripts/check_rag_documents.py

download-models:
	$(PY) scripts/download_models.py --all

download-rag-models:
	$(PY) scripts/download_rag_models.py --all

qdrant-up:
	./scripts/start_qdrant.sh

qdrant-down:
	./scripts/stop_qdrant.sh

index:
	$(PY) scripts/index_documents.py

retrieve:
	$(PY) scripts/test_retrieval.py

retrieval-report:
	$(PY) scripts/evaluate_retrieval.py

run-without-rag:
	./scripts/run_all_without_rag.sh

run-with-rag:
	./scripts/run_all_with_rag.sh

combine-without-rag:
	$(PY) scripts/build_combined_results.py

combine-with-rag:
	$(PY) scripts/build_combined_rag_results.py

check:
	$(PY) -m py_compile scripts/*.py scripts/lib/*.py
	bash -n scripts/*.sh

stop:
	./scripts/stop_vllm.sh || true
	./scripts/stop_qdrant.sh || true

clean-generated: stop
	rm -rf data
	rm -rf models/qwen3-14b-awq/* models/qwen2.5-coder-14b-awq/*
	rm -rf models/qwen3-embedding-0.6b/* models/qwen3-reranker-0.6b/*
	rm -rf source_code/openbao/*
	rm -rf documents/software_project/openbao/*
	rm -rf logs/downloads/* logs/environment/* logs/qdrant/* logs/rag/* logs/vllm/*
	rm -rf results/qwen3-14b/* results/qwen2.5-coder-14b/* results/combined/*
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
