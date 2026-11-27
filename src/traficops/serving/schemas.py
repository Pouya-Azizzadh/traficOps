"""Request/response contracts for the serving API.

Reuses the shared prediction schema constants and the LSTM input conventions. Adds
timestamp + finite-value validation on top of the base request without modifying
the Phase 1 schema module.
"""

from __future__ import annotations

import math
from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from schemas.constants import DEFAULT_FORECAST_HORIZON, DEFAULT_INPUT_WINDOW
from schemas.prediction import PredictRequest as BasePredictRequest


class PredictRequest(BasePredictRequest):
    """Prediction request with optional timestamps for validation.

    ``input_window`` must be ``[input_window][1]`` finite floats. If ``timestamps``
    is provided it must match the window length and be strictly hourly.
    """

    timestamps: list[str] | None = None

    @field_validator("input_window")
    @classmethod
    def _finite(cls, v: list[list[float]]) -> list[list[float]]:
        for i, row in enumerate(v):
            for j, val in enumerate(row):
                if not math.isfinite(val):
                    raise ValueError(f"non-finite value at row {i}, col {j}")
        return v

    @field_validator("timestamps")
    @classmethod
    def _hourly(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return v
        if len(v) != DEFAULT_INPUT_WINDOW:
            raise ValueError(f"timestamps must have {DEFAULT_INPUT_WINDOW} entries")
        parsed = [datetime.fromisoformat(t) for t in v]
        for a, b in zip(parsed, parsed[1:]):
            if (b - a).total_seconds() != 3600:
                raise ValueError("timestamps must be strictly hourly (3600s apart)")
        return v


class PredictResponse(BaseModel):
    """Forecast response (original scale)."""

    series_id: str
    forecast: list[float] = Field(...)
    horizon: int = DEFAULT_FORECAST_HORIZON
    timestamps: list[str] | None = None

    @field_validator("forecast")
    @classmethod
    def _horizon(cls, v: list[float]) -> list[float]:
        if len(v) != DEFAULT_FORECAST_HORIZON:
            raise ValueError(f"forecast must have {DEFAULT_FORECAST_HORIZON} values")
        return v