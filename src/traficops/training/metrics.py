"""Loss / metric helpers (torch-based).

MSE is the training loss; MAE is reported alongside for interpretability. Metrics
operate on tensors and return Python floats.
"""

from __future__ import annotations

import torch


def mse(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """Mean squared error."""
    return float(torch.mean((preds - targets) ** 2).item())


def mae(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """Mean absolute error."""
    return float(torch.mean(torch.abs(preds - targets)).item())