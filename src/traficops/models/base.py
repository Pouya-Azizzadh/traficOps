"""Model interface (architecture-agnostic).

Allows LSTMForecaster (and future GRU/TCN) to be swapped without changing the
trainer/evaluator, which depend only on this interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from torch import nn


class ForecastModel(nn.Module, ABC):
    """Abstract forecasting model: input ``[B, input_window, 1]`` -> ``[B, horizon]``."""

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
        """Return forecasts of shape ``[batch, forecast_horizon]``."""
        raise NotImplementedError

    @property
    @abstractmethod
    def config(self) -> Any:
        """The model configuration object."""
        raise NotImplementedError