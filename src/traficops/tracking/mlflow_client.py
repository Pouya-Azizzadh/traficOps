"""MLflow tracking + model registry integration.

Design:
  * All connection details come from environment / :class:`Settings` — no secrets
    are hardcoded. PostgreSQL is used as the MLflow backend store in deployment
    (``MLFLOW_BACKEND_STORE_URI``); tests use a local file store so no DB driver
    is required.
  * Artifact storage is configurable (``MLFLOW_ARTIFACT_ROOT`` / per-experiment
    ``artifact_location``).
  * High-level helpers log parameters, metrics, training duration, dataset
    version, checkpoints/artifacts, and (optionally) register the model.

The module wraps ``mlflow`` and is reused by the Airflow DAG (Phase 7) so logic
is not duplicated.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import mlflow

from traficops.config import Settings, get_settings
from traficops.utils.logging import get_logger

logger = get_logger(__name__)


def resolve_backend_uri(settings: Settings | None = None) -> str:
    """Return the MLflow backend store URI (PostgreSQL in deployment).

    Falls back to a local SQLite file under ``./mlflow.db`` when unset, so local
    runs work without a database server.
    """
    settings = settings or get_settings()
    return settings.mlflow_backend_store_uri or "sqlite:///mlflow.db"


class TrackingService:
    """Thin, reusable wrapper around MLflow tracking + registry."""

    def __init__(
        self,
        tracking_uri: str | None = None,
        registry_uri: str | None = None,
        artifact_root: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.tracking_uri = tracking_uri or self.settings.mlflow_tracking_uri
        self.registry_uri = registry_uri or self.tracking_uri
        self.artifact_root = artifact_root or self.settings.mlflow_artifact_root

    def configure(self) -> None:
        """Apply tracking/registry/artifact configuration to MLflow."""
        mlflow.set_tracking_uri(self.tracking_uri)
        if self.registry_uri:
            mlflow.set_registry_uri(self.registry_uri)
        logger.info(
            "MLflow configured: tracking=%s registry=%s artifacts=%s",
            self.tracking_uri,
            self.registry_uri,
            self.artifact_root,
        )

    def get_or_create_experiment(self, name: str, artifact_location: str | None = None) -> str:
        """Return the experiment id, creating it if needed."""
        exp = mlflow.get_experiment_by_name(name)
        if exp is not None:
            return exp.experiment_id
        return mlflow.create_experiment(name, artifact_location=artifact_location)

    @contextmanager
    def run(
        self,
        experiment_name: str,
        run_name: str | None = None,
        tags: dict[str, str] | None = None,
        artifact_location: str | None = None,
    ) -> Iterator[Any]:
        """Context manager that yields an active MLflow run."""
        self.configure()
        self.get_or_create_experiment(experiment_name, artifact_location=artifact_location)
        with mlflow.start_run(run_name=run_name, tags=tags) as active:
            yield active

    # --- logging helpers -----------------------------------------------------
    def log_params(self, params: dict[str, Any]) -> None:
        mlflow.log_params({k: _safe(v) for k, v in params.items()})

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        mlflow.log_artifact(str(path), artifact_path=artifact_path)

    def log_artifacts(self, dir_path: str | Path, artifact_path: str | None = None) -> None:
        mlflow.log_artifacts(str(dir_path), artifact_path=artifact_path)

    def log_training(
        self,
        params: dict[str, Any],
        metrics: dict[str, float],
        duration_s: float,
        dataset_version: str | None = None,
        checkpoint_path: str | Path | None = None,
        artifacts_dir: str | Path | None = None,
        extra_tags: dict[str, str] | None = None,
    ) -> None:
        """Log a complete training summary (params, metrics, duration, artifacts)."""
        self.log_params(params)
        self.log_metrics(metrics)
        self.log_metrics({"training_duration_s": float(duration_s)})
        tags = {"model_family": "lstm", "dataset_version": str(dataset_version)}
        if extra_tags:
            tags.update(extra_tags)
        mlflow.set_tags(tags)
        if checkpoint_path is not None:
            self.log_artifact(checkpoint_path, artifact_path="model")
        if artifacts_dir is not None:
            self.log_artifacts(artifacts_dir, artifact_path="preprocessing")

    def log_evaluation(
        self,
        label: str,
        metrics: dict[str, float],
        params: dict[str, Any] | None = None,
    ) -> None:
        """Log evaluation metrics for a named model/baseline (prefixed)."""
        if params:
            self.log_params({f"{label}_{k}": v for k, v in params.items()})
        self.log_metrics({f"{label}_{k}": float(v) for k, v in metrics.items()})

    def register_model(
        self,
        run_id: str,
        name: str,
        artifact_path: str = "model",
        tags: dict[str, str] | None = None,
    ) -> Any:
        """Register a model logged under ``run_id`` into the Model Registry."""
        model_uri = f"runs:/{run_id}/{artifact_path}"
        result = mlflow.register_model(model_uri, name, tags=tags)
        logger.info("Registered %s -> version %s", name, result.version)
        return result


def _safe(value: Any) -> Any:
    """Coerce values MLflow cannot log (e.g. None) into strings."""
    if value is None:
        return "None"
    return value


def measure_duration(start: float) -> float:
    """Return elapsed seconds since ``start`` (from ``time.perf_counter``)."""
    return time.perf_counter() - start