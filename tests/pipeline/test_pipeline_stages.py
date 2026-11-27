"""Run pipeline stage entrypoints end-to-end on synthetic data (tiny config)."""

import json

import pytest

import traficops.pipeline as pipeline


def _tiny_data_cfg():
    return {
        "dataset": {"path": "unused", "frequency": "hourly"},
        "windowing": {"input_window": 4, "forecast_horizon": 2, "stride": 1},
        "split": {"train": 0.70, "val": 0.15, "test": 0.15},
        "scaling": {"method": "standard"},
    }


def _tiny_model_cfg():
    return {
        "model": {"name": "lstm", "input_size": 1, "hidden_size": 8, "num_layers": 1, "dropout": 0.0},
        "training": {
            "batch_size": 4,
            "epochs": 1,
            "learning_rate": 0.01,
            "early_stopping": {"patience": 5, "min_delta": 0.0},
        },
    }


@pytest.fixture
def tiny_configs(monkeypatch):
    def _fake_load_yaml(name):
        return _tiny_data_cfg() if name == "data.yaml" else _tiny_model_cfg()

    monkeypatch.setattr(pipeline, "_load_yaml", _fake_load_yaml)


def _series(offset):
    return [offset + (i % 4) for i in range(40)]


def test_stage_ingest_and_validate(write_tsf, tmp_path):
    path = write_tsf({"T1": _series(0), "T2": _series(100)})
    ingest = pipeline.stage_ingest(dataset_path=path, artifacts_dir=tmp_path)
    assert ingest["num_series"] == 2
    assert (tmp_path / "processed" / "series_metadata.csv").exists()

    val = pipeline.stage_validate(dataset_path=path, artifacts_dir=tmp_path)
    assert val["status"] == "valid"
    assert (tmp_path / "reports" / "validation_report.json").exists()


def test_stage_preprocess_train_evaluate(write_tsf, tmp_path, tiny_configs):
    path = write_tsf({"T1": _series(0), "T2": _series(100)})

    pre = pipeline.stage_preprocess(dataset_path=path, artifacts_dir=tmp_path)
    assert pre["num_series"] == 2
    assert (tmp_path / "preprocess" / "scaler.joblib").exists()

    train = pipeline.stage_train(dataset_path=path, artifacts_dir=tmp_path)
    assert (tmp_path / "models" / "model.pt").exists()
    assert "best_val_loss" in train
    assert json.loads((tmp_path / "metrics" / "train_metrics.json").read_text())["epochs_run"] >= 1

    ev = pipeline.stage_evaluate(dataset_path=path, artifacts_dir=tmp_path)
    assert set(ev) == {"lstm", "seasonal_naive"}
    assert "mse" in ev["lstm"] and "mse" in ev["seasonal_naive"]
    assert (tmp_path / "metrics" / "eval_metrics.json").exists()


def test_cli_dispatch(write_tsf, tmp_path, tiny_configs):
    path = write_tsf({"T1": _series(0)})
    rc = pipeline.main(["validate", "--dataset", str(path), "--artifacts", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "reports" / "validation_report.json").exists()