PYTHON ?= python3
IMAGE ?= sleep-states
OUTPUT_DIR ?= $(CURDIR)/artifacts/docker
BIN := .venv/bin

.DEFAULT_GOAL := help
.PHONY: help install demo test lint docker-build docker-demo docker-test clean

help:  ## Show this list
	@awk -F':.*## ' '/^[a-z-]+:.*## / {printf "%-14s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: .venv/installed  ## Create .venv and install the packages

.venv/installed: requirements.txt
	@$(PYTHON) -c 'import sys; sys.exit("Python 3.10 or newer is needed (found %d.%d). Try: make demo PYTHON=python3.12" % sys.version_info[:2] if sys.version_info < (3, 10) else 0)'
	$(PYTHON) -m venv .venv
	$(BIN)/python -m pip install -r requirements.txt
	touch $@

demo: install  ## Run the analysis and write results/
	$(BIN)/python demo.py

test: install  ## Run the tests
	$(BIN)/python -m pytest

lint: install  ## Check format and style
	$(BIN)/ruff format --check .
	$(BIN)/ruff check .

docker-build:  ## Build the Docker image
	docker build -t $(IMAGE) .

# Mount a separate output directory so tests always see the bundled reference.
docker-demo: docker-build  ## Run the Docker demo and write to OUTPUT_DIR
	mkdir -p "$(OUTPUT_DIR)"
	docker run --rm --network none --user "$$(id -u):$$(id -g)" \
		--mount "type=bind,source=$$(cd "$(OUTPUT_DIR)" && pwd),target=/output" "$(IMAGE)"

docker-test: docker-build  ## Run the tests inside the same Docker image
	docker run --rm --network none "$(IMAGE)" python -m pytest -p no:cacheprovider

clean:  ## Remove .venv and the caches
	rm -rf .venv .pytest_cache .ruff_cache
