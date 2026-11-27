"""PyTorch LSTM forecaster.

Input:  ``[batch_size, input_window, 1]``  (input_window defaults to 168)
Output: ``[batch_size, forecast_horizon]`` (forecast_horizon defaults to 24)

Config is injected via :class:`LSTMConfig` (kept separate from this module).
"""

from __future__ import annotations

import torch
from torch import nn

from traficops.models.base import ForecastModel
from traficops.models.configs import LSTMConfig


class LSTMForecaster(ForecastModel):
    """LSTM encoder + linear head for multi-step forecasting."""

    def __init__(self, config: LSTMConfig | None = None) -> None:
        super().__init__()
        self._config = config or LSTMConfig()
        c = self._config
        # nn.LSTM dropout only applies between layers (num_layers > 1).
        lstm_dropout = c.dropout if c.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=c.input_size,
            hidden_size=c.hidden_size,
            num_layers=c.num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.dropout = nn.Dropout(c.dropout)
        self.head = nn.Linear(c.hidden_size, c.forecast_horizon)

    @property
    def config(self) -> LSTMConfig:
        return self._config

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"Expected 3-D input [B, T, 1], got {tuple(x.shape)}")
        out, _ = self.lstm(x)  # [B, T, hidden]
        last = out[:, -1, :]  # [B, hidden]
        last = self.dropout(last)
        return self.head(last)  # [B, forecast_horizon]