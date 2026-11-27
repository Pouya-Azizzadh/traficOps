"""Evaluation / metrics contracts (Pydantic).

Shared by training, evaluation, baseline comparison, and reporting so metric
definitions are not duplicated.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ForecastMetrics(BaseModel):
    """Forecast accuracy metrics for one series (or an aggregate)."""

    mae: float = Field(..., ge=0)
    rmse: float = Field(..., ge=0)
    mse: float = Field(..., ge=0)
    smape: float = Field(..., ge=0)
    mase: float = Field(..., ge=0)


class EvaluationResult(BaseModel):
    """Evaluation result for a single series, optionally with a baseline."""

    series_id: str
    metrics: ForecastMetrics
    baseline: ForecastMetrics | None = None
    is_aggregate: bool = False