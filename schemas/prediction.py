"""Prediction request/response contracts (Pydantic).

Used by the FastAPI serving layer. Kept free of heavy imports so it can be
imported by API, tests, and clients alike.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from schemas.constants import DEFAULT_FORECAST_HORIZON, DEFAULT_INPUT_WINDOW


class PredictRequest(BaseModel):
    """Incoming prediction request.

    ``input_window`` must be shaped ``[input_window][1]`` (default 168x1).
    """

    series_id: str = Field(..., min_length=1)
    input_window: list[list[float]] = Field(...)

    @field_validator("input_window")
    @classmethod
    def _check_shape(cls, v: list[list[float]]) -> list[list[float]]:
        if len(v) != DEFAULT_INPUT_WINDOW:
            raise ValueError(
                f"input_window must have {DEFAULT_INPUT_WINDOW} rows, got {len(v)}"
            )
        for i, row in enumerate(v):
            if len(row) != 1:
                raise ValueError(f"input_window row {i} must have length 1, got {len(row)}")
        return v


class PredictResponse(BaseModel):
    """Structured prediction response."""

    series_id: str
    forecast: list[float] = Field(...)
    horizon: int = DEFAULT_FORECAST_HORIZON

    @field_validator("forecast")
    @classmethod
    def _check_horizon(cls, v: list[float]) -> list[float]:
        if len(v) != DEFAULT_FORECAST_HORIZON:
            raise ValueError(
                f"forecast must have {DEFAULT_FORECAST_HORIZON} values, got {len(v)}"
            )
        return v