"""Unit tests for the LSTM forecaster: shapes, forward, config, gradients."""

import numpy as np
import pytest
import torch

from traficops.models.configs import LSTMConfig
from traficops.models.lstm import LSTMForecaster


def test_output_shape_default():
    model = LSTMForecaster(LSTMConfig(input_size=1, forecast_horizon=24))
    x = torch.randn(8, 168, 1)
    out = model(x)
    assert out.shape == (8, 24)


def test_output_shape_custom_horizon():
    model = LSTMForecaster(LSTMConfig(forecast_horizon=6, hidden_size=16, num_layers=1))
    out = model(torch.randn(4, 168, 1))
    assert out.shape == (4, 6)


def test_config_injected():
    cfg = LSTMConfig(hidden_size=32, num_layers=3, dropout=0.2, learning_rate=5e-4)
    model = LSTMForecaster(cfg)
    assert model.config is cfg
    assert model.lstm.hidden_size == 32
    assert model.lstm.num_layers == 3


def test_forward_finite():
    model = LSTMForecaster(LSTMConfig(hidden_size=8, num_layers=1))
    out = model(torch.randn(2, 168, 1))
    assert torch.isfinite(out).all()


def test_invalid_rank_raises():
    model = LSTMForecaster(LSTMConfig(hidden_size=8, num_layers=1))
    with pytest.raises(ValueError):
        model(torch.randn(8, 168))


def test_gradients_flow():
    model = LSTMForecaster(LSTMConfig(hidden_size=8, num_layers=1, forecast_horizon=24))
    x = torch.randn(4, 168, 1)
    y = torch.randn(4, 24)
    loss = torch.nn.functional.mse_loss(model(x), y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no gradients computed"
    assert all(torch.isfinite(g).all() for g in grads)


def test_config_validation_rejects_bad_dropout():
    with pytest.raises(Exception):
        LSTMConfig(dropout=1.5)