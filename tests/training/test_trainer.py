"""Unit tests for the Trainer: training, early stopping, checkpoint, repro."""

import numpy as np
import torch

from traficops.models.configs import LSTMConfig, TrainConfig
from traficops.models.lstm import LSTMForecaster
from traficops.training.checkpoint import load_checkpoint
from traficops.training.dataloader import make_loader
from traficops.training.evaluator import evaluate, predict
from traficops.training.trainer import Trainer
from traficops.utils.seeds import set_global_seed


def _tiny_loaders(n=40, input_window=8, horizon=2, batch_size=8, seed=42):
    x = np.random.RandomState(0).randn(n, input_window, 1).astype(np.float32)
    y = np.random.RandomState(1).randn(n, horizon).astype(np.float32)
    train = make_loader(x, y, batch_size=batch_size, shuffle=True, seed=seed)
    val = make_loader(x, y, batch_size=batch_size, shuffle=False, seed=seed)
    return train, val


def _model():
    return LSTMForecaster(
        LSTMConfig(input_size=1, hidden_size=8, num_layers=1, dropout=0.0, forecast_horizon=2)
    )


def test_training_reduces_loss():
    train, val = _tiny_loaders()
    model = _model()
    trainer = Trainer(model, TrainConfig(epochs=5, batch_size=8, learning_rate=0.01), device="cpu")
    result = trainer.fit(train, val)
    assert result.epochs_run >= 1
    assert result.history["train_loss"][-1] < result.history["train_loss"][0]


def test_early_stopping_triggers():
    train, val = _tiny_loaders()
    model = _model()
    # Huge min_delta => no improvement after epoch 1 => stop at epoch 2.
    cfg = TrainConfig(
        epochs=10, batch_size=8, learning_rate=0.01,
        early_stopping_patience=1, early_stopping_min_delta=1e9,
    )
    result = Trainer(model, cfg, device="cpu").fit(train, val)
    assert result.stopped_early is True
    assert result.epochs_run == 2


def test_checkpoint_roundtrip_reproduces_predictions(tmp_path):
    train, val = _tiny_loaders()
    model = _model()
    ckpt = tmp_path / "best.pt"
    trainer = Trainer(model, TrainConfig(epochs=3, batch_size=8, learning_rate=0.01),
                      device="cpu", checkpoint_path=ckpt)
    trainer.fit(train, val)
    assert ckpt.exists()

    x = np.random.RandomState(2).randn(5, 8, 1).astype(np.float32)
    before = predict(model, x)

    # Rebuild a fresh model from the checkpoint config and load weights.
    payload = load_checkpoint(ckpt)
    restored = LSTMForecaster(LSTMConfig(**payload["model_config"]))
    load_checkpoint(ckpt, model=restored)
    after = predict(restored, x)
    np.testing.assert_allclose(before, after, rtol=1e-6)


def test_reproducibility_same_seed():
    x = np.random.RandomState(3).randn(20, 8, 1).astype(np.float32)

    def _run():
        set_global_seed(123)
        model = _model()
        train, val = _tiny_loaders(seed=123)
        Trainer(model, TrainConfig(epochs=3, batch_size=8, learning_rate=0.01, seed=123),
                device="cpu").fit(train, val)
        return predict(model, x)

    np.testing.assert_allclose(_run(), _run(), rtol=1e-6)


def test_evaluate_returns_metrics():
    train, val = _tiny_loaders()
    model = _model()
    Trainer(model, TrainConfig(epochs=1, batch_size=8), device="cpu").fit(train, val)
    metrics = evaluate(model, val)
    assert set(metrics) == {"mse", "mae", "n_samples"}
    assert metrics["mse"] >= 0 and metrics["mae"] >= 0
    assert metrics["n_samples"] == 40