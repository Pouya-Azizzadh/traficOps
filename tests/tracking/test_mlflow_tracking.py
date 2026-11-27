"""Integration tests for MLflow tracking + registry (local file store)."""

import numpy as np
import pytest
import torch

import mlflow
from mlflow import MlflowClient

from traficops.models.configs import LSTMConfig
from traficops.models.lstm import LSTMForecaster
from traficops.tracking.mlflow_client import TrackingService, measure_duration

pytestmark = pytest.mark.integration


@pytest.fixture
def tracker(tmp_path):
    store = f"file://{tmp_path / 'mlruns'}"
    svc = TrackingService(
        tracking_uri=store,
        registry_uri=store,
        artifact_root=str(tmp_path / "artifacts"),
    )
    svc.configure()
    return svc


def test_log_params_and_metrics(tracker):
    with tracker.run("exp-params", run_name="r1") as run:
        tracker.log_params({"hidden_size": 16, "learning_rate": 0.01})
        tracker.log_metrics({"mse": 0.5, "mae": 0.3})
        run_id = run.info.run_id

    loaded = mlflow.get_run(run_id)
    assert loaded.data.params["hidden_size"] == "16"
    assert loaded.data.metrics["mse"] == pytest.approx(0.5)
    assert loaded.data.metrics["mae"] == pytest.approx(0.3)


def test_log_training_includes_duration_and_artifacts(tracker, tmp_path):
    ckpt = tmp_path / "model.pt"
    torch.save({"w": torch.ones(2)}, ckpt)

    start = measure_duration_start()
    with tracker.run("exp-train", run_name="lstm") as run:
        tracker.log_training(
            params={"hidden_size": 8, "num_layers": 1},
            metrics={"val_mse": 0.2, "val_mae": 0.1},
            duration_s=measure_duration(start),
            dataset_version="dvc-abc123",
            checkpoint_path=ckpt,
        )
        run_id = run.info.run_id

    loaded = mlflow.get_run(run_id)
    assert "training_duration_s" in loaded.data.metrics
    assert loaded.data.tags["dataset_version"] == "dvc-abc123"
    artifacts = [a.path for a in MlflowClient().list_artifacts(run_id)]
    assert "model" in artifacts


def test_log_lstm_and_baseline_evaluation(tracker):
    with tracker.run("exp-eval", run_name="compare") as run:
        tracker.log_evaluation("lstm", {"mse": 0.2, "mae": 0.1}, params={"hidden_size": 8})
        tracker.log_evaluation("seasonal_naive", {"mse": 0.5, "mae": 0.4})
        run_id = run.info.run_id

    loaded = mlflow.get_run(run_id)
    assert loaded.data.metrics["lstm_mse"] == pytest.approx(0.2)
    assert loaded.data.metrics["seasonal_naive_mse"] == pytest.approx(0.5)
    assert loaded.data.params["lstm_hidden_size"] == "8"


def test_register_model_in_registry(tracker, tmp_path):
    ckpt = tmp_path / "model.pt"
    torch.save({"w": torch.ones(2)}, ckpt)

    with tracker.run("exp-registry", run_name="reg") as run:
        tracker.log_artifact(ckpt, artifact_path="model")
        run_id = run.info.run_id

    result = tracker.register_model(run_id, "traffic-lstm")
    assert result.version is not None

    # Model is fetchable from the registry.
    mv = MlflowClient().search_model_versions(f"name='traffic-lstm'")
    assert any(m.version == result.version for m in mv)


def test_experiment_reused(tracker):
    with tracker.run("exp-shared", run_name="a"):
        pass
    with tracker.run("exp-shared", run_name="b"):
        pass
    exp = mlflow.get_experiment_by_name("exp-shared")
    assert exp is not None


def measure_duration_start() -> float:
    import time

    return time.perf_counter()