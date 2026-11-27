"""Seasonal Naive forecasting baseline.

Predicts each future step as the observation one full seasonal period earlier
(weekly period = 168 hourly observations). For an input window of the most recent
``input_window`` values, the forecast for horizon step ``h`` (1-indexed) is the
value at lag ``period`` before that future time, i.e. input index
``input_window - period + (h - 1)``.

With the default ``input_window == period == 168`` and ``horizon == 24`` this is
simply the first 24 values of the input window — computed purely from past
observations, so there is no leakage from validation/test data.

The class subclasses :class:`ForecastModel` so it plugs directly into the existing
``evaluate`` / ``predict`` pipeline with the same ``[B, input_window, 1]`` ->
``[B, horizon]`` conventions as the LSTM.
"""

from __future__ import annotations

import numpy as np
import torch
from pydantic import BaseModel, Field

from schemas.training_data import validate_input_tensor, validate_target_tensor
from traficops.models.base import ForecastModel
from traficops.utils.exceptions import DataValidationError


class SeasonalNaiveConfig(BaseModel):
    """Configuration for the Seasonal Naive baseline."""

    input_window: int = Field(default=168, gt=0)
    period: int = Field(default=168, gt=0)  # weekly seasonality (hours)
    forecast_horizon: int = Field(default=24, gt=0)


class SeasonalNaiveBaseline(ForecastModel):
    """Seasonal Naive baseline (no trainable parameters)."""

    def __init__(self, config: SeasonalNaiveConfig | None = None) -> None:
        super().__init__()
        self._config = config or SeasonalNaiveConfig()
        c = self._config
        if c.period > c.input_window:
            raise DataValidationError(
                f"period ({c.period}) must be <= input_window ({c.input_window})"
            )
        if c.forecast_horizon > c.period:
            raise DataValidationError(
                f"forecast_horizon ({c.forecast_horizon}) must be <= period ({c.period})"
            )

    @property
    def config(self) -> SeasonalNaiveConfig:
        return self._config

    def fit(self) -> "SeasonalNaiveBaseline":
        """No-op for API symmetry with trainable models."""
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self._config
        validate_input_tensor(x, input_window=c.input_window)
        # Index of the seasonal-lag value for each horizon step.
        offsets = torch.arange(c.forecast_horizon)
        idx = (c.input_window - c.period) + offsets
        out = x[:, idx, 0]  # [B, forecast_horizon]
        validate_target_tensor(out, forecast_horizon=c.forecast_horizon)
        return out


def seasonal_naive_forecast(x: np.ndarray, period: int = 168, horizon: int = 24) -> np.ndarray:
    """Functional API: ``[N, input_window, 1]`` -> ``[N, horizon]`` (numpy)."""
    model = SeasonalNaiveBaseline(
        SeasonalNaiveConfig(
            input_window=int(x.shape[1]), period=period, forecast_horizon=horizon
        )
    )
    with torch.no_grad():
        return model(torch.as_tensor(np.asarray(x, dtype=np.float32))).numpy()