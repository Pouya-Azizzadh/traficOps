"""Model configuration (separate from model implementation).

Pydantic models so config can be validated and loaded from YAML/env. Keeping this
separate lets GRU/TCN be added later without touching the pipeline.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class LSTMConfig(BaseModel):
    """Configuration for the LSTM forecaster."""

    input_size: int = Field(default=1, gt=0)
    hidden_size: int = Field(default=64, gt=0)
    num_layers: int = Field(default=2, gt=0)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    forecast_horizon: int = Field(default=24, gt=0)
    learning_rate: float = Field(default=1e-3, gt=0.0)


class TrainConfig(BaseModel):
    """Configuration for the training loop."""

    epochs: int = Field(default=50, gt=0)
    batch_size: int = Field(default=64, gt=0)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    early_stopping_patience: int = Field(default=5, ge=0)
    early_stopping_min_delta: float = Field(default=0.0, ge=0.0)
    seed: int = Field(default=42)