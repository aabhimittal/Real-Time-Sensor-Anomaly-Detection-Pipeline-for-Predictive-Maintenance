# Convenience targets for the anomaly-detection pipeline.
# `make help` lists everything.

.DEFAULT_GOAL := help
SHELL := /bin/bash

# Fault to inject when producing (bearing_wear | seal_leak | imbalance).
INJECT ?= bearing_wear
ASSETS ?= 3
DURATION ?= 300

.PHONY: help
help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| sort | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

# --- local dev (no infra) --------------------------------------------------
.PHONY: install
install: ## Install dev dependencies
	pip install -r requirements-dev.txt

.PHONY: test
test: ## Run the unit + integration test suite
	python -m pytest tests/ -v

.PHONY: cov
cov: ## Run tests with coverage
	python -m pytest tests/ --cov=pipeline --cov=flink_jobs --cov=spark_jobs --cov-report=term-missing

# Invoke ruff via `python -m` so it resolves to the version pinned in
# requirements-dev.txt rather than whatever `ruff` happens to be first on PATH. A
# newer ruff on PATH formats some constructs differently, which passes locally and
# then fails the pinned check in CI.
RUFF := python -m ruff

.PHONY: lint
lint: ## Lint with ruff (pinned version)
	$(RUFF) check .
	$(RUFF) format --check .

.PHONY: fmt
fmt: ## Auto-format with ruff (pinned version)
	$(RUFF) format .

.PHONY: demo-local
demo-local: ## Run the full pipeline in-process (no Kafka/Flink/Spark needed)
	python -m scripts.demo_local --assets $(ASSETS) --fault $(INJECT)

.PHONY: demo-learned
demo-learned: ## Train + score the multivariate model in-process; catches what univariate misses
	python -m scripts.demo_learned --assets $(ASSETS)

.PHONY: demo-industrial
demo-industrial: ## Show the hardening layers: dirty data, shutdowns, dropout, RUL, site events
	python -m scripts.demo_industrial

# --- full stack ------------------------------------------------------------
.PHONY: up
up: ## Start the Kafka/Flink/Spark/HDFS stack
	docker compose up -d

.PHONY: down
down: ## Stop the stack
	docker compose down

.PHONY: setup
setup: topics init-hdfs ## Create Kafka topics and HDFS layout

.PHONY: topics
topics: ## Create Kafka topics with retention/compaction policies
	./scripts/create_topics.sh

.PHONY: init-hdfs
init-hdfs: ## Create the HDFS directory layout
	./scripts/init_hdfs.sh

.PHONY: produce
produce: ## Stream sensor data to Kafka (INJECT=bearing_wear ASSETS=3 DURATION=300)
	python -m data_generator.producer --assets $(ASSETS) --duration $(DURATION) --inject $(INJECT)

.PHONY: produce-dry
produce-dry: ## Print generated readings to stdout (no Kafka)
	python -m data_generator.producer --assets $(ASSETS) --duration 5 --dry-run

.PHONY: flink-submit
flink-submit: ## Submit the streaming job to the Flink cluster
	docker compose exec flink-jobmanager flink run -py /opt/flink/jobs/anomaly_job.py

.PHONY: spark-retrain
spark-retrain: ## Run the nightly baseline retrain on Spark
	docker compose exec spark spark-submit /opt/jobs/spark_jobs/nightly_retrain.py

.PHONY: spark-train
spark-train: ## Train the multivariate anomaly model on Spark (writes model JSON to HDFS)
	docker compose exec spark spark-submit /opt/jobs/spark_jobs/train_model.py

.PHONY: spark-audit
spark-audit: ## Run the weekly data-quality audit on Spark
	docker compose exec spark spark-submit /opt/jobs/spark_jobs/data_quality_audit.py

.PHONY: clean
clean: ## Remove caches and local artifacts
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov **/__pycache__ 2>/dev/null || true
