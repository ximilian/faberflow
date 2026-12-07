.DEFAULT_GOAL := help
UV ?= uv
RUN := $(UV) run

.PHONY: help install test test-fast cov lint typecheck bandit zizmor format format-check format-fix check clean

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "} {printf "  %-14s %s\n", $$1, $$2}'

install: ## Sync dependencies (including dev group)
	$(UV) sync

test: ## Run the full test suite
	$(RUN) python -m pytest

test-fast: ## Run tests excluding those requiring the Go or Kotlin toolchains
	$(RUN) python -m pytest -m "not go and not kotlin"

cov: ## Run tests with branch coverage report
	$(RUN) python -m pytest --cov --cov-report=term-missing

lint: ## Run ruff lint checks
	$(RUN) ruff check src tests

typecheck: ## Run pyright (standard mode) on src
	$(RUN) pyright

bandit: ## Run bandit security scan on src
	$(RUN) bandit -c pyproject.toml -r src

zizmor: ## Audit GitHub workflows with zizmor
	uvx zizmor --config .github/zizmor.yml .github/workflows

format: ## Format code with ruff
	$(RUN) ruff format src tests

format-check: ## Verify formatting without changing files
	$(RUN) ruff format --check src tests

format-fix: ## Apply ruff autofixes and format
	$(RUN) ruff check --fix src tests
	$(RUN) ruff format src tests

check: lint typecheck format-check test ## Run lint, typecheck, format check and tests

clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov dist
	find . -type d -name __pycache__ -not -path './.venv/*' -prune -exec rm -rf {} +
