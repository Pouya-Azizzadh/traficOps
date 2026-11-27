"""Model loading for serving (no training).

Two sources are supported:
  * ``artifact``  — load the trained checkpoint + saved scaler from the artifacts
    directory (explicit, env-configured).
  * ``mlflow``    — download the registered model checkpoint from the MLflow Model
    Registry and load it with the local scaler artifact.

Inference preprocessing reuses the SAME scaler that was fit on training data, so
serving matches training exactly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch

from traficops.config import get_settings
from traficops.models.configs import LSTMConfig
from traficops.models.lstm import LSTMForecaster
from traficops.data.preprocess import ScalerBundle
from traficops.training.checkpoint import load_checkpoint
from traficops.utils.exceptions import TrafficMLOpsError
from traficops.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ModelBundle:
    """Everything needed to serve predictions."""

    model: LSTMForecaster
    scaler: ScalerBundle
    input_window: int
    horizon: int
    name: str
    version: str
    source: str


def _artifacts_dir() -> Path:
    root = Path(os.environ.get("TRAFFICOPS_REPO_ROOT", Path.cwd()))
    return Path(os.environ.get("TRAFFICOPS_ARTIFACTS_DIR", root / "artifacts"))


def _resolve_input_window() -> int:
    """Input window from env override or configs/data.yaml (default 168)."""
    env = os.environ.get("TRAFFICOPS_INPUT_WINDOW")
    if env:
        return int(env)
    try:
        import yaml

        root = Path(os.environ.get("TRAFFICOPS_REPO_ROOT", Path.cwd()))
        cfg_path = Path(os.environ.get("TRAFFICOPS_CONFIG_DIR", root / "configs")) / "data.yaml"
        if cfg_path.exists():
            data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            return int(data.get("windowing", {}).get("input_window", 168))
    except Exception:  # pragma: no cover - config best-effort
        pass
    return 168


def _load_bundle_from_checkpoint(
    ckpt: Path, scaler: ScalerBundle, name: str, version: str, source: str
) -> ModelBundle:
    payload = load_checkpoint(ckpt)  # includes model_config
    cfg = LSTMConfig(**payload["model_config"])
    model = LSTMForecaster(cfg)
    load_checkpoint(ckpt, model=model)
    model.eval()
    return ModelBundle(
        model=model,
        scaler=scaler,
        input_window=_resolve_input_window(),
        horizon=cfg.forecast_horizon,
        name=name,
        version=version,
        source=source,
    )


def load_from_artifacts(artifacts_dir: str | Path | None = None) -> ModelBundle:
    """Load checkpoint + scaler from the artifacts directory."""
    artifacts = Path(artifacts_dir) if artifacts_dir else _artifacts_dir()
    ckpt = artifacts / "models" / "model.pt"
    scaler_path = artifacts / "preprocess" / "scaler.joblib"
    if not ckpt.exists():
        raise TrafficMLOpsError(f"Model checkpoint not found: {ckpt}")
    if not scaler_path.exists():
        raise TrafficMLOpsError(f"Scaler not found: {scaler_path}")
    scaler = ScalerBundle.load(scaler_path)
    return _load_bundle_from_checkpoint(ckpt, scaler, name="traffic-lstm", version="artifact", source="artifact")


def load_from_mlflow(model_name: str | None = None, stage: str | None = None) -> ModelBundle:
    """Download the registered model checkpoint from MLflow and load it."""
    import mlflow
    from mlflow import MlflowClient

    settings = get_settings()
    name = model_name or settings.model_name
    stage = stage or settings.model_stage
    client = MlflowClient()
    versions = client.get_latest_versions(name, stages=[stage])
    if not versions:
        raise TrafficMLOpsError(f"No model version found for {name!r} stage {stage!r}")
    version = versions[0]
    run_id = version.run_id
    local = mlflow.artifacts.download_artifacts(
        run_uri=f"runs:/{run_id}/model", dst_path=str(_artifacts_dir() / "mlflow")
    )
    ckpt = Path(local) / "model.pt"
    scaler = ScalerBundle.load(_artifacts_dir() / "preprocess" / "scaler.joblib")
    return _load_bundle_from_checkpoint(ckpt, scaler, name=name, version=str(version.version), source="mlflow")


def load_default_bundle() -> ModelBundle:
    """Load based on env ``TRAFFICOPS_MODEL_SOURCE`` (default: artifact)."""
    source = os.environ.get("TRAFFICOPS_MODEL_SOURCE", "artifact").lower()
    if source == "mlflow":
        return load_from_mlflow()
    return load_from_artifacts()