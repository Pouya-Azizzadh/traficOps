"""Integration test: Phase 2 preprocessing -> Phase 3 training (synthetic)."""

import numpy as np

from traficops.data.pipeline import run_preprocessing
from traficops.models.configs import LSTMConfig, TrainConfig
from traficops.models.lstm import LSTMForecaster
from traficops.training.dataloader import loaders_from_result
from traficops.training.evaluator import evaluate, predict
from traficops.training.trainer import Trainer


def _config():
    return {
        "windowing": {"input_window": 4, "forecast_horizon": 2, "stride": 1},
        "split": {"train": 0.70, "val": 0.15, "test": 0.15},
        "scaling": {"method": "standard"},
    }


def _series(offset):
    return [offset + i * 0.01 for i in range(40)]


def test_preprocess_to_train_integration(write_tsf, tmp_path):
    path = write_tsf({"T1": _series(0), "T2": _series(100)})
    result = run_preprocessing(path, config=_config())

    train_loader, val_loader, test_loader = loaders_from_result(result, batch_size=4, seed=42)

    model = LSTMForecaster(
        LSTMConfig(input_size=1, hidden_size=8, num_layers=1, dropout=0.0, forecast_horizon=2)
    )
    ckpt = tmp_path / "model.pt"
    trainer = Trainer(
        model,
        TrainConfig(epochs=3, batch_size=4, learning_rate=0.01, seed=42),
        device="cpu",
        checkpoint_path=ckpt,
    )
    res = trainer.fit(train_loader, val_loader)

    assert res.epochs_run >= 1
    assert ckpt.exists()

    # Shapes flow through: predict on test windows -> [N, 2].
    xt, yt, *_ = result.stack_split("test")
    preds = predict(model, xt)
    assert preds.shape == (xt.shape[0], 2)

    metrics = evaluate(model, test_loader)
    assert metrics["n_samples"] == xt.shape[0]
    assert np.isfinite(metrics["mse"])