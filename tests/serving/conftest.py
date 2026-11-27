"""Shared serving fixtures: a synthetic (untrained) ModelBundle + artifacts."""

import numpy as np
import pytest

from traficops.data.preprocess import fit_scaler
from traficops.models.configs import LSTMConfig
from traficops.models.lstm import LSTMForecaster
from traficops.serving.model_loader import ModelBundle
from traficops.training.checkpoint import save_checkpoint

INPUT_WINDOW = 168
HORIZON = 24


@pytest.fixture
def bundle():
    cfg = LSTMConfig(input_size=1, hidden_size=8, num_layers=1, dropout=0.0, forecast_horizon=HORIZON)
    model = LSTMForecaster(cfg)
    scaler = fit_scaler([np.random.RandomState(0).randn(300)])
    return ModelBundle(
        model=model,
        scaler=scaler,
        input_window=INPUT_WINDOW,
        horizon=HORIZON,
        name="traffic-lstm",
        version="test",
        source="artifact",
    )


@pytest.fixture
def artifacts(tmp_path, bundle):
    """Persist a checkpoint + scaler so load_from_artifacts can be exercised."""
    ckpt = tmp_path / "models" / "model.pt"
    save_checkpoint(ckpt, bundle.model, optimizer=None, epoch=1, best_val_loss=0.1)
    bundle.scaler.save(tmp_path / "preprocess" / "scaler.joblib")
    return tmp_path