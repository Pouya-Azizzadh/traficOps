"""Airflow DAG for the TrafiCops ML pipeline.

Orchestration only — all business logic lives in ``src/traficops/``:

  * Data stages (ingest → validate → preprocess → train → evaluate) are executed
    by coordinating the existing **DVC** pipeline (``dvc repro <stage>``). The DAG
    does NOT reimplement preprocessing/training/evaluation.
  * The final ``log_mlflow`` task reuses ``traficops.tracking.TrackingService`` to
    log the produced metrics/checkpoint and register the model.

Import safety: this module only builds the DAG object. No data loading, training,
or DVC execution happens at import time. Heavy imports (mlflow) are done lazily
inside the task callable.

Configuration is environment-based (no hardcoded credentials or machine paths).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator

from traficops.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_OWNER = "traficops"


def repo_root() -> Path:
    """Repo root from env (fallback: parent of this dags/ directory)."""
    return Path(os.environ.get("TRAFFICOPS_REPO_ROOT", Path(__file__).resolve().parents[1]))


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _dvc_cmd(stage: str) -> str:
    """Bash command to reproduce a single DVC stage from the repo root."""
    root = repo_root()
    return f"cd {root} && dvc repro {stage}"


def _on_failure(context) -> None:  # pragma: no cover - runtime callback
    ti = context.get("task_instance")
    logger.error("Task failed: %s", getattr(ti, "task_id", "unknown"))


def log_mlflow_run() -> None:
    """Log metrics + register model using the existing TrackingService.

    Reads the small JSON reports produced by the DVC stages and the trained
    checkpoint. Imports are lazy so DAG import stays cheap.
    """
    from traficops.tracking import TrackingService

    root = repo_root()
    artifacts = Path(os.environ.get("TRAFFICOPS_ARTIFACTS_DIR", root / "artifacts"))
    experiment = os.environ.get("TRAFFICOPS_MLFLOW_EXPERIMENT", "traffic-lstm")
    model_name = os.environ.get("TRAFFICOPS_MODEL_NAME", "traffic-lstm")

    train_metrics = _read_json(artifacts / "metrics" / "train_metrics.json")
    eval_metrics = _read_json(artifacts / "metrics" / "eval_metrics.json")
    ckpt = artifacts / "models" / "model.pt"

    svc = TrackingService()
    with svc.run(experiment, run_name="airflow") as run:
        if train_metrics:
            svc.log_metrics(
                {
                    "best_val_loss": train_metrics.get("best_val_loss", float("nan")),
                    "training_duration_s": train_metrics.get("training_duration_s", 0.0),
                }
            )
        if eval_metrics:
            svc.log_evaluation("lstm", eval_metrics.get("lstm", {}))
            svc.log_evaluation("seasonal_naive", eval_metrics.get("seasonal_naive", {}))
        if ckpt.exists():
            svc.log_artifact(ckpt, artifact_path="model")
            svc.register_model(run.info.run_id, model_name)
    logger.info("MLflow logging complete for experiment %s", experiment)


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


default_args = {
    "owner": DEFAULT_OWNER,
    "depends_on_past": False,
    "retries": _int_env("TRAFFICOPS_DAG_RETRIES", 2),
    "retry_delay": timedelta(minutes=_int_env("TRAFFICOPS_DAG_RETRY_DELAY_MIN", 5)),
    "execution_timeout": timedelta(minutes=_int_env("TRAFFICOPS_DAG_TIMEOUT_MIN", 60)),
    "on_failure_callback": _on_failure,
}

with DAG(
    dag_id="traficops_pipeline",
    default_args=default_args,
    description="TrafiCops end-to-end ML pipeline (coordinates DVC stages + MLflow logging)",
    schedule=None,  # manual trigger; change via env/CLI as needed
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["mlops", "traficops"],
) as dag:
    ingest = BashOperator(
        task_id="ingest",
        bash_command=_dvc_cmd("ingest"),
        execution_timeout=timedelta(minutes=_int_env("TRAFFICOPS_DAG_TIMEOUT_MIN", 60)),
    )
    validate = BashOperator(task_id="validate", bash_command=_dvc_cmd("validate"))
    preprocess = BashOperator(task_id="preprocess", bash_command=_dvc_cmd("preprocess"))
    train = BashOperator(
        task_id="train",
        bash_command=_dvc_cmd("train"),
        execution_timeout=timedelta(minutes=_int_env("TRAFFICOPS_DAG_TRAIN_TIMEOUT_MIN", 180)),
    )
    evaluate = BashOperator(task_id="evaluate", bash_command=_dvc_cmd("evaluate"))
    log_mlflow = PythonOperator(
        task_id="log_mlflow",
        python_callable=log_mlflow_run,
    )

    # Linear dependency chain; DVC also enforces the same order via stage deps.
    ingest >> validate >> preprocess >> train >> evaluate >> log_mlflow