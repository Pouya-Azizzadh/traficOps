# TrafiCops — System Architecture

> Production-oriented MLOps project for univariate time-series forecasting on the
> Monash **San Francisco Traffic** dataset. This document is derived **only** from
> the actual repository contents (`src/`, `schemas/`, `dags/`, `configs/`,
> `monitoring/`, `docker/`, `.github/`, `docker-compose.yml`, `dvc.yaml`).
> Items that are implemented but not verified end-to-end are marked **Not Verified**.

---

## 1. Project Overview

**Goal.** Provide a complete, modular MLOps workflow that ingests the San Francisco
Traffic dataset, validates and preprocesses it without leakage, trains a PyTorch
LSTM forecaster (with a Seasonal Naive baseline), tracks experiments in MLflow,
orchestrates the pipeline with DVC and Airflow, serves predictions via FastAPI, and
exposes monitoring through Prometheus/Grafana.

**Problem solved.** Forecast the next 24 hours of road occupancy for each of 862
independent freeway time series, with reproducible data/version/model management.

**Dataset (Monash TSF).**
- File: `data/traffic_hourly_dataset.tsf` (Git-ignored, DVC-tracked).
- **862** univariate time series, **hourly** frequency, period **2015–2016**.
- Each series has the same length (**17,544** observations) — derived at runtime,
  never hardcoded.
- Series are **never concatenated**; each keeps its `series_name` and timestamps.

**Primary system input/output.**
- Input: a raw TSF dataset → sliding windows of shape `[168, 1]` (past 168 hours).
- Output: a 24-step forecast `[24]` per series (original scale via inverse scaling).

---

## 2. High-Level System Architecture

```mermaid
flowchart TD
    subgraph Data_Layer["Data Layer"]
        RAW["Raw Dataset<br/>traffic_hourly_dataset.tsf"]
        INGEST["Data Ingestion<br/>tsf_loader.load_tsf"]
        VALID["Data Validation<br/>validate_dataset + schemas"]
        SPLIT["Chronological Split<br/>70/15/15 per series"]
        PREP["Preprocessing + Scaling<br/>StandardScaler (train only)"]
        WIN["Window Generation<br/>168 -> 24, stride 1"]
    end

    subgraph Model_Layer["Model Layer"]
        LSTM["LSTM Forecaster<br/>[B,168,1]->[B,24]"]
        BASE["Seasonal Naive Baseline<br/>period 168"]
        TRAIN["Training<br/>Adam + MSE + Early Stopping"]
        EVAL["Evaluation<br/>LSTM vs Baseline"]
    end

    subgraph MLOps_Layer["MLOps Layer"]
        DVC["DVC Pipeline<br/>dvc.yaml"]
        AF["Airflow DAG<br/>traficops_dag"]
        MLF["MLflow Tracking + Registry"]
        PG["PostgreSQL"]
    end

    subgraph Serve_Layer["Serving & Monitoring"]
        API["FastAPI Serving"]
        PROM["Prometheus"]
        GRAF["Grafana"]
    end

    DC["Docker Compose"]

    RAW --> INGEST --> VALID --> SPLIT --> PREP --> WIN
    WIN --> TRAIN
    WIN --> BASE
    TRAIN --> LSTM
    TRAIN --> EVAL
    BASE --> EVAL
    LSTM --> EVAL
    EVAL --> MLF
    TRAIN --> MLF
    MLF --> PG
    DVC -. orchestrates .-> INGEST
    DVC -. orchestrates .-> TRAIN
    DVC -. orchestrates .-> EVAL
    AF -. triggers .-> DVC
    AF --> MLF
    API --> MLF
    API --> PROM --> GRAF
    DC -. runs .-> API
    DC -. runs .-> MLF
    DC -. runs .-> AF
    DC -. runs .-> PROM
    DC -. runs .-> GRAF
    DC -. runs .-> PG
```

---

## 3. Data Engineering Architecture

```mermaid
flowchart TD
    A["TSF file"] --> B["tsf_loader.load_tsf<br/>parse 3 colon fields"]
    B --> C["Preserve series_name + start_timestamp<br/>(explicit format %Y-%m-%d %H-%M-%S)"]
    C --> D["Build per-series hourly timestamps<br/>preserve series boundaries"]
    D --> E["derive_series_length<br/>(assert equal length across series)"]
    E --> F["validate_dataset<br/>metadata + observations schemas"]
    F --> G["Chronological split per series<br/>train 70 / val 15 / test 15"]
    G --> H["Fit StandardScaler on TRAIN only"]
    H --> I["Transform val/test with train scaler"]
    I --> J["Window generation per series per split<br/>input 168, horizon 24, stride 1"]
    J --> K["Tensors [N,168,1] / [N,24]<br/>no window crosses series/split boundary"]
```

Key guarantees (from code): series IDs and timestamps preserved; series never
concatenated; scaler fit on training data only; windows generated independently per
series and per split so they never cross series or split boundaries.

---

## 4. Machine Learning Architecture

```mermaid
flowchart TD
    subgraph Train["Training (LSTM)"]
        T1["Loaders from PreprocessResult<br/>train shuffled, val/test deterministic"] --> T2["LSTMForecaster<br/>input [B,168,1] -> [B,24]"]
        T2 --> T3["MSE loss + Adam"]
        T3 --> T4["Validation loss each epoch"]
        T4 --> T5{"Improved?"}
        T5 -- yes --> T6["Save best checkpoint<br/>(+ optional disk checkpoint)"]
        T5 -- no --> T7["Early stopping counter"]
        T6 --> T8["Restore best weights"]
        T7 --> T8
    end

    subgraph Base["Seasonal Naive Baseline"]
        B1["period = 168, horizon = 24"] --> B2["forecast = seasonal-lag values<br/>(parameter-free, ForecastModel)"]
    end

    subgraph Eval["Evaluation"]
        E1["evaluate(model, test_loader)"] --> E2["Metrics: MSE, MAE"]
        E3["Seasonal Naive on same test split"] --> E2
    end

    T8 --> E1
    B2 --> E3
```

**LSTM shapes:** input `[batch, 168, 1]` → output `[batch, 24]`.

**Metrics.** The evaluation schema (`schemas/evaluation.py`) defines **MAE, RMSE,
MSE, sMAPE, MASE**. The current evaluator (`training/evaluator.py`) computes
**MSE and MAE** only; RMSE/sMAPE/MASE are defined in the schema but **not yet
computed** (Not Verified as live metrics).

---

## 5. MLOps Pipeline Architecture

### 5.1 DVC pipeline (`dvc.yaml`)

```mermaid
flowchart LR
    I["ingest<br/>series_metadata.csv + report"] --> V["validate<br/>validation_report.json"]
    V --> P["preprocess<br/>scaler + window_metadata + config"]
    P --> T["train<br/>model.pt + train_metrics.json"]
    T --> E["evaluate<br/>eval_metrics.json (LSTM + Seasonal Naive)"]
```

Each stage runs `python -m traficops.pipeline <stage>` (thin wrappers over
`src/traficops/`). Large window arrays are re-derived deterministically; DVC tracks
the raw data and small artifacts.

### 5.2 Airflow DAG (`dags/traficops_dag.py`, `dag_id=traficops_pipeline`)

```mermaid
flowchart LR
    ING["ingest<br/>(dvc repro ingest)"] --> VAL["validate<br/>(dvc repro validate)"]
    VAL --> PRE["preprocess<br/>(dvc repro preprocess)"]
    PRE --> TR["train<br/>(dvc repro train)"]
    TR --> EV["evaluate<br/>(dvc repro evaluate)"]
    EV --> LOG["log_mlflow<br/>(PythonOperator -> TrackingService)"]
```

**Airflow ↔ DVC.** Data stages are `BashOperator`s that call `dvc repro <stage>`;
Airflow coordinates DVC and does not reimplement logic. The final `log_mlflow`
task reuses `traficops.tracking.TrackingService` to log metrics and register the
model.

---

## 6. Experiment Tracking and Model Registry

```mermaid
flowchart TD
    TR["Training / Evaluation"] --> TS["TrackingService<br/>(configure + run + log)"]
    TS --> MLF["MLflow Tracking Server"]
    TS --> REG["Model Registry<br/>register_model(run_id, name)"]
    MLF --> BE["Backend store<br/>env MLFLOW_BACKEND_STORE_URI<br/>(PostgreSQL in Docker)"]
    MLF --> ART["Artifact store<br/>env MLFLOW_ARTIFACT_ROOT"]
    REG --> CKPT["Model checkpoint<br/>(logged as 'model' artifact)"]
    TS -. fallback .-> SQL["resolve_backend_uri default<br/>sqlite:///mlflow.db"]
```

- **Docker:** MLflow uses PostgreSQL backend (`traficops_mlflow`) + persistent
  `mlflow_artifacts` volume (per `docker-compose.yml`).
- **Local fallback:** `resolve_backend_uri` returns `sqlite:///mlflow.db` when the
  env var is unset; tests use a local file store.
- Registry registration is supported; **no registered model exists yet** (Not
  Verified) because no training run has produced a checkpoint.

---

## 7. Model Serving Architecture

```mermaid
flowchart TD
    C["Client"] --> F["FastAPI app (create_app)"]
    F --> RV["Request validation<br/>(Pydantic: shape, finite, hourly timestamps)"]
    RV --> ML["ModelBundle<br/>loaded once at startup (lifespan)"]
    ML --> PP["preprocess_input<br/>scale with saved training scaler"]
    PP --> INF["predict_scaled<br/>model [1,168,1]->[1,24]"]
    INF --> INV["inverse_scale<br/>back to original scale"]
    INV --> RESP["PredictResponse (24 values)"]
    ML -. "no model (TRAFFICOPS_ALLOW_NO_MODEL)" .-> NM["bundle = None -> /ready 503, /predict 503"]
    RV -. "invalid input" .-> ERR["422 validation error (sanitized)"]
```

**Endpoints (actual):** `GET /health`, `GET /ready`, `GET /model/info`,
`POST /predict`, `GET /metrics`.

**Behavior (from code):** model loads once at startup (no training). If no model is
available and `TRAFFICOPS_ALLOW_NO_MODEL` is set, the app starts with `bundle=None`;
`/ready` returns 503 and `/predict` returns 503. Model source is `artifact`
(default) or `mlflow` via `TRAFFICOPS_MODEL_SOURCE`. **No real checkpoint exists
yet → live serving Not Verified.**

---

## 8. Monitoring Architecture

```mermaid
flowchart LR
    API["FastAPI /metrics"] -->|"scrape job traficops-api"| PROM["Prometheus"]
    NE["Node Exporter"] -->|"scrape job node"| PROM
    PROM --> DS["Provisioned Prometheus datasource"]
    DS --> GRAF["Grafana"]
    DASH["Provisioned dashboard<br/>traficops-overview.json"] --> GRAF
```

**Metrics exposed by the API (existing, no duplicates):**
`traficops_requests_total{method,endpoint,status}`,
`traficops_request_latency_seconds` (histogram),
`traficops_predictions_total`.

**Dashboard panels:** request rate, latency percentiles (p50/p95/p99 via
`histogram_quantile`), HTTP 5xx error rate, API availability/readiness (`up`), and
prediction rate. Provisioning files live under `monitoring/grafana/`.

---

## 9. Infrastructure and Deployment Architecture

```mermaid
flowchart TD
    subgraph Compose["docker-compose.yml (network: traficops)"]
        DB["db (postgres:16-alpine)<br/>vol: pgdata"]
        MLF["mlflow<br/>vol: mlflow_artifacts"]
        API["api (FastAPI)<br/>vol: artifacts:ro"]
        AI["airflow-init (one-shot)"]
        AWS["airflow-webserver"]
        AFS["airflow-scheduler"]
        PROM["prometheus<br/>vol: prometheus_data"]
        GRAF["grafana<br/>vol: grafana_data"]
        NE["node-exporter"]
    end

    DB -->|healthy| MLF
    DB -->|healthy| API
    DB -->|healthy| AI
    AI -->|completed| AWS
    AI -->|completed| AFS
    MLF --> API
    API -->|scrape| PROM
    NE -->|scrape| PROM
    PROM --> GRAF
```

- **9 services:** `db, mlflow, api, airflow-init, airflow-webserver,
  airflow-scheduler, prometheus, grafana, node-exporter`.
- Volumes: `pgdata, mlflow_artifacts, prometheus_data, grafana_data`.
- Restart policies + health checks defined; ports exposed per `.env`.
- **Compose config is valid**, but containers were **Not Verified** (registry RBAC
  blocked image pulls).

---

## 10. CI/CD Architecture

```mermaid
flowchart LR
    CB["Checkout"] --> SP["Setup Python 3.11"]
    SP --> INST["pip install -e .[dev]"]
    INST --> LINT["ruff check src tests schemas"]
    LINT --> TEST["pytest -q"]
```

Workflow: `.github/workflows/ci.yml` (push/PR to `main`). No deploy/publish steps
exist.

---

## 11. End-to-End Operational Flow

```mermaid
flowchart TD
    RAW["Raw TSF"] --> DP["Data Pipeline<br/>(ingest->validate->preprocess)"]
    DP --> MT["Model Training (LSTM)"]
    DP --> MB["Seasonal Naive Baseline"]
    MT --> EVAL["Evaluation"]
    MB --> EVAL
    EVAL --> TRK["MLflow Tracking + Registry"]
    TRK --> SRV["FastAPI Serving"]
    SRV --> MON["Prometheus + Grafana"]
    AF["Airflow"] -. orchestrates .-> DP
    AF -. orchestrates .-> MT
    AF -. orchestrates .-> EVAL
    AF -. log .-> TRK
    DVC["DVC"] -. stages .-> DP
    DC["Docker Compose"] -. hosts .-> SRV
    DC -. hosts .-> TRK
    DC -. hosts .-> MON
```

---

## 12. Repository Architecture

```
traficops/
├── dvc.yaml                     # DVC stages: ingest→validate→preprocess→train→evaluate
├── docker-compose.yml           # 9-service stack
├── .github/workflows/ci.yml     # CI: install → ruff → pytest
├── configs/                     # data.yaml, model.yaml, paths.yaml
├── dags/traficops_dag.py        # Airflow DAG (coordinates DVC + MLflow logging)
├── docker/                      # Dockerfiles (api/mlflow/airflow) + pins + postgres init
├── monitoring/                  # prometheus.yml, grafana provisioning + dashboard
├── schemas/                     # Pandera (tabular) + Pydantic (config/API) schemas
├── src/traficops/
│   ├── config.py                # env-based Settings (pydantic-settings)
│   ├── pipeline.py              # stage entrypoints (used by DVC/Airflow)
│   ├── data/                    # tsf_loader, validate, split, preprocess, windows, pipeline
│   ├── models/                  # base (ForecastModel), configs, lstm
│   ├── training/                # dataloader, trainer, evaluator, metrics, checkpoint
│   ├── baselines/               # seasonal_naive
│   ├── tracking/                # mlflow_client (TrackingService)
│   ├── serving/                 # app, model_loader, inference, schemas
│   └── utils/                   # logging, seeds, exceptions
└── tests/                       # unit + integration (synthetic data)
```

---

## 13. Architecture Status

| Component | Implementation Status | Automated Test Status | Live Integration Status | Notes |
|-----------|----------------------|-----------------------|--------------------------|-------|
| Schemas (raw/processed/training/prediction/evaluation) | Implemented | Tested | Not Verified (live) | Pandera + Pydantic |
| Data ingestion/validation/split/preprocess/window | Implemented | Tested | Not Verified (full data) | Synthetic + 3-series real subset only |
| LSTM model + training | Implemented | Tested | Not Verified | No checkpoint produced |
| Seasonal Naive baseline | Implemented | Tested | Not Verified | Metrics on synthetic only |
| Metrics (MSE/MAE) | Implemented | Tested | Not Verified | RMSE/sMAPE/MASE defined in schema, not computed |
| MLflow TrackingService + Registry | Implemented | Tested (mocked/file store) | Not Verified | No registered model yet |
| DVC pipeline (`dvc.yaml`) | Implemented | Config-tested; synthetic repro verified | Not Verified (root `dvc.lock` absent) | Full run not executed |
| Airflow DAG | Implemented | Static + live structure tested | Not Verified (DAG not executed) | Coordinates `dvc repro` |
| FastAPI serving | Implemented | Tested (synthetic bundle) | Not Verified | No real checkpoint; no-model mode 503 |
| Prometheus config + `/metrics` | Implemented | Tested | Not Verified (no live scrape) | Reuses existing metrics |
| Grafana provisioning + dashboard | Implemented | Tested (files) | Not Verified | Dashboard not loaded live |
| PostgreSQL / MLflow / Airflow services | Implemented (compose) | Compose config valid | Not Verified | Registry RBAC blocked pulls |
| Docker Compose | Implemented | `docker compose config` valid | Not Verified | Containers not started |
| CI workflow | Implemented | YAML validated | Not Verified | Not executed |

> Reminder: a passing test ≠ a running service; a valid Compose file ≠ started
> containers; serving code ≠ an existing checkpoint; synthetic tests ≠ full-dataset
> training. Unverified items are explicitly marked **Not Verified**.
```