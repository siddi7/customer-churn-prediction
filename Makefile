.PHONY: help install dev-install test lint format clean build docker-build docker-run docs serve train

# Default target
help:
	@echo "Available commands:"
	@echo "  install        Install package and dependencies"
	@echo "  dev-install    Install package in development mode with dev dependencies"
	@echo "  test           Run tests"
	@echo "  lint           Run linting checks"
	@echo "  format         Format code with black and isort"
	@echo "  clean          Clean up generated files"
	@echo "  build          Build distribution packages"
	@echo "  docker-build   Build Docker image"
	@echo "  docker-run     Run Docker container"
	@echo "  docs           Generate documentation"
	@echo "  serve          Start API server"
	@echo "  train          Train models with sample data"

# Installation
install:
	pip install -r requirements.txt
	pip install -e .

dev-install:
	pip install -r requirements.txt
	pip install -e ".[dev]"
	pre-commit install

# Testing
test:
	pytest tests/ -v --cov=churn_prediction --cov-report=html --cov-report=term

test-unit:
	pytest tests/unit/ -v

test-integration:
	pytest tests/integration/ -v

# Code quality
lint:
	flake8 src/ tests/
	mypy src/churn_prediction/ --ignore-missing-imports

format:
	black src/ tests/
	isort src/ tests/

format-check:
	black --check src/ tests/
	isort --check-only src/ tests/

# Cleanup
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .coverage
	rm -rf htmlcov/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/

# Build
build: clean
	python setup.py sdist bdist_wheel

# Docker
docker-build:
	docker build -t churn-prediction:latest .

docker-run:
	docker run -p 8000:8000 churn-prediction:latest

docker-compose-up:
	docker-compose up -d

docker-compose-down:
	docker-compose down -v

# Documentation
docs:
	sphinx-build -b html docs/ docs/_build/html

# Serving
serve:
	churn-serve --host 0.0.0.0 --port 8000

# Training
train:
	churn-train --sample --optimize --output-dir ./outputs

train-quick:
	churn-train --sample --no-optimize --output-dir ./outputs

# Data
create-sample-data:
	churn-train create-sample-data --output-dir ./data --samples 10000

# Testing pipeline
test-pipeline:
	churn-train test-pipeline

# Model prediction
predict-batch:
	churn-predict --model-path ./outputs/models/xgboost_best_model.pkl \
	             --data-path ./data/churn_data.csv \
	             --output-path ./predictions.csv

# Security
security-check:
	bandit -r src/ -f json -o bandit-report.json

# Setup development environment
setup-dev: dev-install
	@echo "Development environment setup complete!"
	@echo "Run 'make test' to verify installation"

# CI/CD simulation
ci: format-check lint test security-check
	@echo "All CI checks passed!"