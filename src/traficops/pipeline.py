"""Pipeline stage entrypoints (reused by DVC and Airflow).

Each ``stage_*`` function is a thin orchestration wrapper around the existing
``traficops`` modules (data, models, training, baselines, tracking). No business
logic is duplicated here — stages only wire modules together and persist small
reports/artifacts.

Run a single stage from the CLI::

    python -m traficops.pipeline ingest
    python -m traficops.pipeline validate
    python -m traficops.pipeline preprocess
    python -m traficops.pipeline train
    python -m traficops.pipeline evaluate

Large intermediates (window arrays) are intentionally NOT persisted; ``train`` and
``evaluate`` re-derive windows deterministically from the raw dataset (cheap and
reproducible) so DVC only tracks small artifacts and the raw data.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import yaml

from traficops.baselines.seasonal_naive import SeasonalNaiveBaseline, SeasonalNaiveConfig
from traficops.data.pipeline import load_data_config, run_preprocessing
from traficops.data.tsf_loader import load_tsf
from traficops.data.validate import validate_dataset
from traficops.models.configs import LSTMConfig, TrainConfig
from traficops.models.lstm import LSTMForecaster
from traficops.training.checkpoint import save_checkpoint
from traficops.training.dataloader import loaders_from_result
from traficops.training.evaluator import evaluate
from traficops.training.trainer import Trainer
from traficops.utils.logging import get_logger
from traficops.utils.seeds import set_global_seed

logger = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
# Config dir can be overridden (e.g. for a small DVC validation run) via env;
# defaults to the repo configs/ so the committed dvc.yaml is unaffected.
CONFIG_DIR = Path(os.environ.get("TRAFFICOPS_CONFIG_DIR", REPO_ROOT / "configs"))


def _load_yaml(name: str) -> dict:
    path = CONFIG_DIR / name
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _dataset_path(data_cfg: dict) -> Path:
    return REPO_ROOT / data_cfg["dataset"]["path"]


# --- Stages -------------------------------------------------------------------
def stage_ingest(dataset_path: str | Path | None = None, artifacts_dir: str | Path | None = None) -> dict:
    """Ingest the raw TSF: parse and persist small metadata + report."""
    data_cfg = _load_yaml("data.yaml")
    artifacts = Path(artifacts_dir) if artifacts_dir else REPO_ROOT / "artifacts"
    ds_path = Path(dataset_path) if dataset_path else _dataset_path(data_cfg)

    data = load_tsf(ds_path)
    processed = artifacts / "processed"
    reports = artifacts / "reports"
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    data.metadata.to_csv(processed / "series_metadata.csv", index=False)
    report = {
        "num_series": int(len(data.metadata)),
        "series_length": int(data.series_length),
        "frequency": data.frequency,
    }
    _write_json(reports / "ingest_report.json", report)
    logger.info("Ingest complete: %s", report)
    return report


def stage_validate(dataset_path: str | Path | None = None, artifacts_dir: str | Path | None = None) -> dict:
    """Validate the dataset via the shared schemas; persist a report."""
    data_cfg = _load_yaml("data.yaml")
    artifacts = Path(artifacts_dir) if artifacts_dir else REPO_ROOT / "artifacts"
    ds_path = Path(dataset_path) if dataset_path else _dataset_path(data_cfg)

    data = load_tsf(ds_path)
    validate_dataset(data, require_hourly=True)
    report = {
        "status": "valid",
        "num_series": int(len(data.metadata)),
        "series_length": int(data.series_length),
        "frequency": data.frequency,
    }
    _write_json(artifacts / "reports" / "validation_report.json", report)
    logger.info("Validation complete: %s", report)
    return report


def stage_preprocess(dataset_path: str | Path | None = None, artifacts_dir: str | Path | None = None) -> dict:
    """Preprocess + window; persist scaler, config and window metadata."""
    data_cfg = _load_yaml("data.yaml")
    artifacts = Path(artifacts_dir) if artifacts_dir else REPO_ROOT / "artifacts"
    ds_path = Path(dataset_path) if dataset_path else _dataset_path(data_cfg)

    result = run_preprocessing(ds_path, config=data_cfg)
    out = artifacts / "preprocess"
    result.save_artifacts(out)
    summary = {
        "num_series": len(result.splits),
        "series_length": result.series_length,
        "num_window_sets": len(result.windows),
        "artifacts_dir": str(out),
    }
    _write_json(artifacts / "reports" / "preprocess_report.json", summary)
    logger.info("Preprocess complete: %s", summary)
    return summary


def _build_train_config(model_cfg: dict, data_cfg: dict) -> tuple[LSTMConfig, TrainConfig]:
    m = model_cfg["model"]
    t = model_cfg["training"]
    es = t.get("early_stopping", {})
    horizon = int(data_cfg["windowing"]["forecast_horizon"])
    lstm_cfg = LSTMConfig(
        input_size=int(m.get("input_size", 1)),
        hidden_size=int(m["hidden_size"]),
        num_layers=int(m["num_layers"]),
        dropout=float(m.get("dropout", 0.0)),
        forecast_horizon=horizon,
        learning_rate=float(t["learning_rate"]),
    )
    train_cfg = TrainConfig(
        epochs=int(t["epochs"]),
        batch_size=int(t["batch_size"]),
        learning_rate=float(t["learning_rate"]),
        early_stopping_patience=int(es.get("patience", 5)),
        early_stopping_min_delta=float(es.get("min_delta", 0.0)),
        seed=42,
    )
    return lstm_cfg, train_cfg


def stage_train(dataset_path: str | Path | None = None, artifacts_dir: str | Path | None = None) -> dict:
    """Train the LSTM; persist checkpoint + train metrics."""
    data_cfg = _load_yaml("data.yaml")
    model_cfg = _load_yaml("model.yaml")
    artifacts = Path(artifacts_dir) if artifacts_dir else REPO_ROOT / "artifacts"
    ds_path = Path(dataset_path) if dataset_path else _dataset_path(data_cfg)

    lstm_cfg, train_cfg = _build_train_config(model_cfg, data_cfg)
    set_global_seed(train_cfg.seed)

    result = run_preprocessing(ds_path, config=data_cfg)
    train_loader, val_loader, _ = loaders_from_result(
        result, batch_size=train_cfg.batch_size, seed=train_cfg.seed
    )

    model = LSTMForecaster(lstm_cfg)
    ckpt_path = artifacts / "models" / "model.pt"
    start = time.perf_counter()
    trainer = Trainer(
        model, train_cfg, device="cpu", checkpoint_path=ckpt_path
    )
    res = trainer.fit(train_loader, val_loader)
    duration = time.perf_counter() - start

    metrics = {
        "best_val_loss": res.best_val_loss,
        "best_epoch": res.best_epoch,
        "epochs_run": res.epochs_run,
        "stopped_early": res.stopped_early,
        "training_duration_s": duration,
        "checkpoint": str(ckpt_path),
    }
    _write_json(artifacts / "metrics" / "train_metrics.json", metrics)
    logger.info("Train complete: best_val_loss=%.6f", res.best_val_loss)
    return metrics


def stage_evaluate(dataset_path: str | Path | None = None, artifacts_dir: str | Path | None = None) -> dict:
    """Evaluate LSTM + Seasonal Naive on the test split; persist metrics."""
    from schemas.evaluation import EvaluationResult, ForecastMetrics  # noqa: F401 (schema reuse)

    data_cfg = _load_yaml("data.yaml")
    model_cfg = _load_yaml("model.yaml")
    artifacts = Path(artifacts_dir) if artifacts_dir else REPO_ROOT / "artifacts"
    ds_path = Path(dataset_path) if dataset_path else _dataset_path(data_cfg)

    lstm_cfg, train_cfg = _build_train_config(model_cfg, data_cfg)
    result = run_preprocessing(ds_path, config=data_cfg)
    _, _, test_loader = loaders_from_result(
        result, batch_size=train_cfg.batch_size, seed=train_cfg.seed
    )

    # LSTM: rebuild architecture and load trained checkpoint.
    ckpt_path = artifacts / "models" / "model.pt"
    model = LSTMForecaster(lstm_cfg)
    if ckpt_path.exists():
        import torch

        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model_state_dict"])
    lstm_metrics = evaluate(model, test_loader)

    # Seasonal Naive baseline on the same test split.
    baseline = SeasonalNaiveBaseline(
        SeasonalNaiveConfig(
            input_window=int(data_cfg["windowing"]["input_window"]),
            period=int(data_cfg["windowing"]["input_window"]),
            forecast_horizon=int(data_cfg["windowing"]["forecast_horizon"]),
        )
    )
    baseline_metrics = evaluate(baseline, test_loader)

    report = {
        "lstm": lstm_metrics,
        "seasonal_naive": baseline_metrics,
    }
    _write_json(artifacts / "metrics" / "eval_metrics.json", report)
    logger.info("Evaluate complete: lstm_mse=%.6f", lstm_metrics["mse"])
    return report


STAGES = {
    "ingest": stage_ingest,
    "validate": stage_validate,
    "preprocess": stage_preprocess,
    "train": stage_train,
    "evaluate": stage_evaluate,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Traffic MLOps pipeline stages")
    parser.add_argument("stage", choices=list(STAGES))
    parser.add_argument("--dataset", default=None, help="override dataset path")
    parser.add_argument("--artifacts", default=None, help="override artifacts dir")
    args = parser.parse_args(argv)

    kwargs: dict[str, Any] = {}
    if args.dataset:
        kwargs["dataset_path"] = args.dataset
    if args.artifacts:
        kwargs["artifacts_dir"] = args.artifacts
    STAGES[args.stage](**kwargs)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())