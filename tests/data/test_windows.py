"""Tests for sliding-window generation and boundary safety."""

import numpy as np
import pandas as pd
import pytest

from traficops.data.windows import generate_split_windows, make_windows
from traficops.utils.exceptions import DataValidationError


def test_make_windows_shapes_and_count():
    values = np.arange(10, dtype=float)
    x, y, starts = make_windows(values, input_window=4, forecast_horizon=2, stride=1)
    # count = n - (input+horizon) + 1 = 10 - 6 + 1 = 5
    assert x.shape == (5, 4, 1)
    assert y.shape == (5, 2)
    assert starts.tolist() == [0, 1, 2, 3, 4]


def test_make_windows_stride():
    values = np.arange(10, dtype=float)
    x, _, starts = make_windows(values, input_window=4, forecast_horizon=2, stride=2)
    assert starts.tolist() == [0, 2, 4]
    assert x.shape[0] == 3


def test_make_windows_first_window_values():
    values = np.arange(10, dtype=float)
    x, y, _ = make_windows(values, input_window=4, forecast_horizon=2)
    np.testing.assert_allclose(x[0].reshape(-1), [0, 1, 2, 3])
    np.testing.assert_allclose(y[0], [4, 5])


def test_make_windows_too_short_raises():
    with pytest.raises(DataValidationError):
        make_windows(np.arange(5, dtype=float), input_window=4, forecast_horizon=2)


def test_generate_split_windows_timestamps_and_id():
    idx = pd.date_range("2015-01-01 00:00:01", periods=10, freq="h")
    series = pd.Series(np.arange(10, dtype=float), index=idx, name="T7")
    ws = generate_split_windows(series, "train", input_window=4, forecast_horizon=2)
    assert ws.series_id == "T7"
    assert ws.split == "train"
    assert len(ws) == 5
    # First window: start at idx[0], end at idx[0 + 4 + 2 - 1] = idx[5].
    assert ws.window_start_ts[0] == idx[0]
    assert ws.window_end_ts[0] == idx[5]
    # Last window end is the final timestamp.
    assert ws.window_end_ts[-1] == idx[-1]


def test_windows_do_not_cross_split_boundary():
    # A short split shorter than span must raise (cannot form a full window).
    idx = pd.date_range("2015-01-01", periods=5, freq="h")
    series = pd.Series(np.arange(5, dtype=float), index=idx, name="T")
    with pytest.raises(DataValidationError):
        generate_split_windows(series, "val", input_window=4, forecast_horizon=2)