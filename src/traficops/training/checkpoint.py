"""Best-model checkpoint save/load.

A checkpoint bundles everything needed to resume/evaluate: model weights, the
model config (rebuild architecture), optimizer state, epoch, and best val loss.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from traficops.models.base import ForecastModel


def save_checkpoint(
    path: str | Path,
    model: ForecastModel,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    best_val_loss: float,
    extra: dict[str, Any] | None = None,
) -> None:
    """Persist a training checkpoint to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": model.config.model_dump(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "extra": extra or {},
    }
    torch.save(payload, path)


def load_checkpoint(
    path: str | Path,
    model: ForecastModel | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint.

    If ``model`` is provided, its weights are restored in place. Returns the raw
    payload (including ``model_config``) so callers can rebuild the architecture.
    """
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if model is not None:
        model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return payload