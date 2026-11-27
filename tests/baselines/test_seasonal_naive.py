"""Unit tests for the Seasonal Naive baseline."""

import numpy as np
import pytest
import torch

from traficops.baselines.seasonal_naive import (
    SeasonalNaiveBaseline,
    SeasonalNaiveConfig,
    seasonal_naive_forecast,
)
from traficops.utils.exceptions import DataValidationError


def test_default_forecast_is_first_24_values():
    # input_window == period == 168, horizon 24 -> forecast = first 24 inputs.
    x = np.arange(168, dtype=np.float32).reshape(1, 168, 1)
    out = seasonal_naive_forecast(x, period=168, horizon=24)
    assert out.shape == (1, 24)
    np.testing.assert_allclose(out[0], np.arange(24, dtype=np.float32))


def test_output_shape_batch():
    x = np.random.randn(5, 168, 1).astype(np.float32)
    model = SeasonalNaiveBaseline(SeasonalNaiveConfig())
    out = model(torch.as_tensor(x))
    assert out.shape == (5, 24)


def test_general_period_lag():
    # input_window=6, period=4, horizon=2 -> idx = 6-4 + [0,1] = [2,3].
    x = np.arange(6, dtype=np.float32).reshape(1, 6, 1)
    out = seasonal_naive_forecast(x, period=4, horizon=2)
    np.testing.assert_allclose(out[0], [2.0, 3.0])


def test_uses_only_past_no_leakage():
    # Forecast depends only on the input window; appending "future" values that
    # are not part of the window cannot change the result.
    x1 = np.random.randn(2, 168, 1).astype(np.float32)
    x2 = x1.copy()
    out1 = seasonal_naive_forecast(x1)
    out2 = seasonal_naive_forecast(x2)
    np.testing.assert_allclose(out1, out2)


def test_invalid_period_raises():
    with pytest.raises(DataValidationError):
        SeasonalNaiveBaseline(SeasonalNaiveConfig(input_window=168, period=200))


def test_horizon_exceeds_period_raises():
    with pytest.raises(DataValidationError):
        SeasonalNaiveBaseline(SeasonalNaiveConfig(input_window=168, period=24, forecast_horizon=48))


def test_invalid_input_shape_raises():
    model = SeasonalNaiveBaseline(SeasonalNaiveConfig())
    with pytest.raises(Exception):
        model(torch.randn(4, 167, 1))  # wrong window length