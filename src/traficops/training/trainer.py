"""Training loop with MSE loss, Adam optimizer, early stopping, checkpointing.

Reuses Phase 2 loaders (built from the leakage-safe splits) and the model
interface. No data leakage: the optimizer only ever sees the training loader;
validation is used solely for early-stopping / best-model selection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from traficops.models.base import ForecastModel
from traficops.models.configs import TrainConfig
from traficops.training.checkpoint import save_checkpoint
from traficops.utils.logging import get_logger
from traficops.utils.seeds import set_global_seed

logger = get_logger(__name__)


@dataclass
class TrainResult:
    """Outcome of a training run."""

    history: dict[str, list[float]] = field(default_factory=dict)
    best_val_loss: float = float("inf")
    best_epoch: int = -1
    stopped_early: bool = False
    epochs_run: int = 0


class Trainer:
    """Drives the training loop with early stopping and best-model checkpointing."""

    def __init__(
        self,
        model: ForecastModel,
        train_config: TrainConfig | None = None,
        device: str = "cpu",
        checkpoint_path: str | Path | None = None,
    ) -> None:
        self.model = model.to(device)
        self.config = train_config or TrainConfig()
        self.device = device
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        # MSE loss + Adam optimizer (per requirements).
        self.loss_fn = nn.MSELoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.config.learning_rate
        )

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> TrainResult:
        """Train the model. Returns a :class:`TrainResult`.

        The best model (lowest validation loss) is checkpointed (if a path was
        given) and restored into ``self.model`` at the end.
        """
        set_global_seed(self.config.seed)
        patience = self.config.early_stopping_patience
        min_delta = self.config.early_stopping_min_delta

        history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        best_val = float("inf")
        best_epoch = -1
        best_state: dict | None = None
        epochs_no_improve = 0
        stopped_early = False

        for epoch in range(1, self.config.epochs + 1):
            train_loss = self._train_one_epoch(train_loader)
            val_loss = self._val_loss(val_loader)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            improved = val_loss < (best_val - min_delta)
            if improved:
                best_val = val_loss
                best_epoch = epoch
                epochs_no_improve = 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                if self.checkpoint_path is not None:
                    save_checkpoint(
                        self.checkpoint_path,
                        self.model,
                        self.optimizer,
                        epoch=epoch,
                        best_val_loss=best_val,
                        extra={"train_loss": train_loss, "val_loss": val_loss},
                    )
            else:
                epochs_no_improve += 1
                if patience > 0 and epochs_no_improve >= patience:
                    stopped_early = True
                    logger.info("Early stopping at epoch %d (best %d)", epoch, best_epoch)
                    break

        # Restore best weights.
        if best_state is not None:
            self.model.load_state_dict(best_state)

        return TrainResult(
            history=history,
            best_val_loss=best_val,
            best_epoch=best_epoch,
            stopped_early=stopped_early,
            epochs_run=len(history["train_loss"]),
        )

    def _train_one_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total = 0.0
        n = 0
        for xb, yb in loader:
            xb = xb.to(self.device)
            yb = yb.to(self.device)
            self.optimizer.zero_grad()
            preds = self.model(xb)
            loss = self.loss_fn(preds, yb)
            loss.backward()
            self.optimizer.step()
            bs = xb.shape[0]
            total += float(loss.item()) * bs
            n += bs
        return total / max(n, 1)

    @torch.no_grad()
    def _val_loss(self, loader: DataLoader) -> float:
        self.model.eval()
        total = 0.0
        n = 0
        for xb, yb in loader:
            xb = xb.to(self.device)
            yb = yb.to(self.device)
            preds = self.model(xb)
            loss = self.loss_fn(preds, yb)
            bs = xb.shape[0]
            total += float(loss.item()) * bs
            n += bs
        return total / max(n, 1)