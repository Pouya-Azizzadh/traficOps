# Project Context — Traffic Time Series MLOps

## 1. Project Overview

Build a production-oriented Time Series MLOps project using the Monash San Francisco Traffic dataset.

The project must cover the complete machine learning lifecycle:

- Data ingestion and validation
- ETL and preprocessing
- Sliding-window generation
- PyTorch model training
- MLflow experiment tracking
- Model evaluation and artifact management
- FastAPI model serving
- Apache Airflow orchestration
- PostgreSQL metadata storage
- DVC data and pipeline versioning
- Prometheus metrics collection
- Grafana monitoring and dashboards
- Automated testing
- Docker-based deployment
- GitHub Actions CI/CD

This is a Mini MLOps project. Keep the implementation modular, simple, maintainable, and extensible.

Do not introduce unnecessary enterprise-level complexity.

## 2. Dataset Description

Dataset path:

`data/traffic_hourly_dataset.tsf`

Dataset format: Monash Time Series Format (TSF).

Dataset metadata:

- Dataset name: San Francisco Traffic
- Number of time series: 862
- Frequency: Hourly
- Time period: 2015–2016
- Equal-length series: True
- Missing values according to metadata: False
- Series type: Univariate
- Target: Road occupancy rate

TSF metadata:

- `series_name`: Series identifier
- `start_timestamp`: Starting timestamp
- `frequency`: hourly
- `missing`: false
- `equallength`: true

Each data record contains:

- A series identifier
- A starting timestamp
- A sequence of numerical observations

Important:

Each of the 862 time series must be treated as an independent series.

Never concatenate different series into one continuous time series.

Use a dedicated TSF parser, preferably the `aeon` library, instead of treating the file as a regular CSV.

Preserve series identifiers and temporal information throughout the pipeline.

## 3. Technology Stack

- Python 3.11+
- PyTorch
- NumPy
- Pandas
- aeon
- Pandera
- Scikit-learn
- MLflow
- PostgreSQL
- Apache Airflow
- FastAPI
- Pydantic
- DVC
- Pytest
- HTTPX
- Prometheus
- Grafana
- Docker
- Docker Compose
- GitHub Actions
- Ruff

## 4. Time Series Modeling Requirements

The project must use univariate time series forecasting.

No manually engineered input features are required.

Use sliding-window supervised learning.

Initial configuration:

- Input window: 168 observations (7 days)
- Forecast horizon: 24 observations (1 day)
- Sampling frequency: Hourly
- Window stride: 1

Implement a PyTorch LSTM forecasting model.

The model must support multi-step forecasting.

Input shape:

`[batch_size, input_window, 1]`

Output shape:

`[batch_size, forecast_horizon]`

Keep model configuration separate from model implementation.

The architecture must allow future integration of GRU and TCN models without redesigning the entire pipeline.

## 5. Data Processing Requirements

Implement the following pipeline:

1. Load the TSF dataset.
2. Validate dataset metadata and series structure.
3. Validate timestamps and numerical observations.
4. Check missing values, NaN, Inf, duplicate and invalid values.
5. Preserve individual series identifiers.
6. Split each series chronologically.
7. Fit the scaler using training data only.
8. Transform validation and test data using the fitted scaler.
9. Generate sliding windows independently for each series.
10. Convert samples to PyTorch tensors.
11. Save processed artifacts and metadata.

Avoid data leakage.

Never fit preprocessing transformations on validation or test data.

Do not automatically remove legitimate traffic peaks as outliers.

Store preprocessing configuration and fitted scaler artifacts.

## 6. Model Training Requirements

Implement:

- PyTorch LSTM
- Training loop
- Validation loop
- Early stopping
- Checkpoint saving
- Reproducible random seeds
- Model evaluation
- Experiment tracking using MLflow

Use these metrics:

- MAE
- RMSE
- MSE
- sMAPE
- MASE

Evaluate individual series and aggregate results.

Use a simple baseline for comparison, such as Seasonal Naive.

Log model parameters, metrics, dataset version, preprocessing configuration, and artifacts in MLflow.

## 7. MLOps Requirements

### DVC
Version the dataset and preprocessing pipeline.

Keep large data files out of Git.

### MLflow
Track experiments and model artifacts.

Use PostgreSQL as the MLflow backend store.

### PostgreSQL
Store application metadata, dataset information, model versions, and prediction metadata.

Avoid storing large time series arrays directly in PostgreSQL.

### Airflow
Create a DAG for:

Data Loading → Validation → Preprocessing → Training → Evaluation → MLflow Logging.

### FastAPI
Implement:

- GET /health
- GET /ready
- GET /model/info
- POST /predict
- GET /metrics

Load the production model once during application startup.

Validate prediction inputs and return structured responses.

### Prometheus and Grafana

Monitor:

- API request count
- API latency
- API error rate
- Prediction count
- Model performance metrics
- Data quality metrics
- Data drift status
- Prediction drift status
- Training pipeline status

Implement data drift detection using statistical comparisons between reference and recent observations.

Use window-based monitoring to account for temporal behavior.

Do not report concept drift without actual ground truth and evidence of model performance degradation.

## 8. Testing Requirements

Use Pytest.

Implement:

- Unit tests for data validation
- Unit tests for preprocessing
- Windowing shape tests
- Data leakage tests
- PyTorch model shape tests
- Training and evaluation tests
- FastAPI endpoint tests
- MLflow integration tests
- Database integration tests
- Drift detection tests
- End-to-end pipeline tests

Tests must use small synthetic datasets where possible.

Do not require the complete dataset for every unit test.

## 9. Engineering Principles

Follow these principles:

- Clean and modular architecture
- Type hints
- PEP 8
- Separation of concerns
- Configuration-driven implementation
- Dependency injection where appropriate
- Structured logging
- Centralized exception handling
- Reproducibility
- Idempotent pipeline tasks
- Environment-based configuration
- No hardcoded credentials
- No data leakage
- Explicit artifact versioning
- Meaningful documentation

## 10. Scope Restrictions

This is a Mini Project.

Do not implement Kafka, Kubernetes, distributed training, complex feature stores, or multiple model architectures in the initial version.

Focus on one complete and reliable end-to-end workflow.

Prefer working, tested, maintainable code over unnecessary abstractions.

## 11. Development Expectations

Before implementing:

1. Inspect the repository.
2. Inspect the actual TSF dataset format.
3. Understand the dataset structure.
4. Propose the final directory structure.
5. Identify implementation dependencies.
6. Explain the execution order.

Implement the project incrementally.

After each phase:

- Run relevant tests.
- Fix errors.
- Update documentation.
- Verify integration with previously implemented components.

Never create placeholder implementations for core functionality.

The final project must be runnable using Docker Compose and documented in README.md.

---

## 12. Implementation Status & Setup (living section)

### Progress
- Phase 0 Scaffolding — done
- Phase 1 Schema layer — done
- Phase 2 Ingestion / validation / preprocessing / windowing — done
- Phase 3 LSTM model + training — done
- Phase 4 Seasonal Naive baseline — done
- Phase 5 MLflow + PostgreSQL (backend config) — done
- Phase 6 DVC pipeline — done (validated)
- Phase 7 Airflow DAG — done
- Phase 8 FastAPI serving — done
- Phase 9 Prometheus + Grafana monitoring — done
- Phase 10 Docker/Compose + CI/CD — done (Dockerfiles, compose validated; container smoke test blocked by registry RBAC)
- Root `dvc.lock` still not generated (documented limitation; not committed).

## Phase 11 — Final validation (verified results)

Verified in this environment:
- Full test suite: **160 passed, 0 failed, 0 skipped** (`pytest -q`).
- `docker compose config`: **valid** (9 services).
- Git: dataset untracked + Git-ignored; `data/...tsf.dvc` staged; nothing committed.

Not yet verified (blocked, not claimed as passing):
- Container services (PostgreSQL/MLflow/Airflow/FastAPI/Prometheus/Grafana/Node
  Exporter): image pulls denied by registry RBAC
  (`pull access denied ... RBAC: access denied`); only `python:3.11-slim` is local.
- Model serving from MLflow registry + 24h forecast: **no trained checkpoint exists**
  (`artifacts/` absent) and training was not run (needs approval).
- LSTM vs Seasonal Naive metrics (MAE/RMSE/MSE/sMAPE/MASE) on the real test split:
  **not computed** — no checkpoint; metrics are never invented.
- Root `dvc.lock`: not generated (full 50-epoch run is expensive; approval required).

Dependency note (local vs Docker pins): local `fsspec==2023.12.2` (Airflow-downgraded)
vs Docker pin `2024.6.1`; local `torch==2.13.0` vs pin `2.2.2`; `psycopg` not installed
locally (no live DB). Docker pins are the documented compatible set.

### Setup
1. Python 3.11+.
2. Install deps: `python -m pip install -r requirements.txt` (or `pip install -e ".[dev,orchestration]"`).
3. `cp .env.example .env` and set MLflow/PostgreSQL values (no secrets in code).
4. Run tests: `python -m pytest -q` (use `-m "not slow"` to skip the real-dataset test).

### Execution
- Preprocess + train via the Python API (see README.md).
- MLflow tracking/registry via `traficops.tracking.TrackingService`; PostgreSQL is
  configured as the MLflow backend store through `MLFLOW_BACKEND_STORE_URI`.
- DVC and Airflow orchestration wrap these same modules (no logic duplication).