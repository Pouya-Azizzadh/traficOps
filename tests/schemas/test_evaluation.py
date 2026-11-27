"""Tests for Pydantic evaluation contracts (no pandera needed)."""

import pytest

from schemas.evaluation import EvaluationResult, ForecastMetrics


def _metrics():
    return ForecastMetrics(mae=0.1, rmse=0.2, mse=0.04, smape=1.5, mase=0.9)


def test_metrics_valid():
    m = _metrics()
    assert m.rmse >= m.mae


def test_metrics_negative_rejected():
    with pytest.raises(Exception):
        ForecastMetrics(mae=-0.1, rmse=0.2, mse=0.04, smape=1.5, mase=0.9)


def test_evaluation_result_with_baseline():
    res = EvaluationResult(series_id="T1", metrics=_metrics(), baseline=_metrics())
    assert res.baseline is not None
    assert res.is_aggregate is False


def test_evaluation_result_aggregate():
    res = EvaluationResult(series_id="ALL", metrics=_metrics(), is_aggregate=True)
    assert res.is_aggregate is True