"""Model evaluation and inference helpers."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from traficops.models.base import ForecastModel
from traficops.training.metrics import mae, mse


@torch.no_grad()
def evaluate(
    model: ForecastModel,
    loader: DataLoader,
    device: str = "cpu",
) -> dict[str, float]:
    """Compute MSE and MAE over a DataLoader (no gradient, no leakage).

    Returns:
        ``{"mse": ..., "mae": ..., "n_samples": ...}``.
    """
    model.eval()
    total_mse = 0.0
    total_mae = 0.0
    n = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        preds = model(xb)
        bs = xb.shape[0]
        total_mse += mse(preds, yb) * bs
        total_mae += mae(preds, yb) * bs
        n += bs
    if n == 0:
        return {"mse": float("nan"), "mae": float("nan"), "n_samples": 0}
    return {"mse": total_mse / n, "mae": total_mae / n, "n_samples": n}


@torch.no_grad()
def predict(model: ForecastModel, x: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Run inference on a ``[N, input_window, 1]`` array -> ``[N, horizon]``."""
    model.eval()
    x_t = torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)
    preds = model(x_t)
    return preds.cpu().numpy()