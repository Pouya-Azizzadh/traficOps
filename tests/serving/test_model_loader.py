"""Tests for serving model loading (artifact + mocked MLflow)."""

import numpy as np
import pytest

from traficops.serving import model_loader
from traficops.serving.model_loader import load_from_artifacts, load_from_mlflow


def test_load_from_artifacts(artifacts, monkeypatch):
    monkeypatch.setenv("TRAFFICOPS_INPUT_WINDOW", "168")
    bundle = load_from_artifacts(artifacts_dir=artifacts)
    assert bundle.input_window == 168
    assert bundle.horizon == 24
    assert bundle.source == "artifact"
    x = np.zeros((1, 168, 1), dtype=np.float32)
    import torch

    out = bundle.model(torch.as_tensor(x))
    assert out.shape == (1, 24)


def test_load_from_artifacts_missing_raises(tmp_path):
    from traficops.utils.exceptions import TrafficMLOpsError

    with pytest.raises(TrafficMLOpsError):
        load_from_artifacts(artifacts_dir=tmp_path)


def test_load_from_mlflow_mocked(artifacts, monkeypatch):
    monkeypatch.setenv("TRAFFICOPS_INPUT_WINDOW", "168")
    monkeypatch.setenv("TRAFFICOPS_ARTIFACTS_DIR", str(artifacts))

    class _V:
        run_id = "run123"
        version = "3"

    class _Client:
        def get_latest_versions(self, name, stages=None):
            return [_V()]

    import mlflow

    monkeypatch.setattr(mlflow, "MlflowClient", lambda: _Client())
    monkeypatch.setattr(
        mlflow.artifacts,
        "download_artifacts",
        lambda run_uri, dst_path=None: str(artifacts / "models"),
    )

    bundle = load_from_mlflow(model_name="traffic-lstm", stage="Production")
    assert bundle.source == "mlflow"
    assert bundle.version == "3"
    assert bundle.horizon == 24