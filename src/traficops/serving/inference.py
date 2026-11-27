"""Inference helpers: preprocessing that exactly matches training + prediction.

The input window is scaled with the SAME fitted scaler used during training, then
fed to the model; the output is inverse-transformed back to the original scale.
"""

from __future__ import annotations

import numpy as np
import torch

from schemas.training_data import validate_input_tensor
from traficops.data.preprocess import ScalerBundle
from traficops.models.base import ForecastModel


def preprocess_input(values: list[list[float]], scaler: ScalerBundle, input_window: int) -> torch.Tensor:
    """Scale a raw ``[input_window][1]`` window into a model-ready tensor."""
    arr = np.asarray(values, dtype=np.float32).reshape(input_window, 1)
    validate_input_tensor(arr.reshape(1, input_window, 1), input_window=input_window)
    scaled = scaler.scaler.transform(arr).reshape(1, input_window, 1)
    return torch.as_tensor(scaled, dtype=torch.float32)


@torch.no_grad()
def predict_scaled(model: ForecastModel, x: torch.Tensor) -> np.ndarray:
    """Run the model on a scaled input tensor -> scaled forecast ``[horizon]``."""
    model.eval()
    return model(x).cpu().numpy().reshape(-1)


def inverse_scale(scaler: ScalerBundle, scaled_forecast: np.ndarray) -> np.ndarray:
    """Inverse-transform a scaled forecast back to the original scale."""
    reshaped = np.asarray(scaled_forecast, dtype=float).reshape(-1, 1)
    return scaler.scaler.inverse_transform(reshaped).reshape(-1)