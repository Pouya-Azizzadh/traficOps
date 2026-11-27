"""Tests for training-sample schema: tensor checks + window metadata + boundaries.

Tensor validation and window-boundary math run WITHOUT pandera. The Pandera
window-metadata ``.validate`` tests are skipped if pandera is absent.
"""

import numpy as np
import pandas as pd
import pytest

from schemas.training_data import (
    HAS_PANDERA,
    compute_window_timestamps,
    validate_input_tensor,
    validate_target_tensor,
    window_metadata_schema,
)
from traficops.utils.exceptions import SchemaValidationError

requires_pandera = pytest.mark.skipif(not HAS_PANDERA, reason="pandera not installed")


def test_input_tensor_valid():
    validate_input_tensor(np.zeros((4, 168, 1), dtype=np.float32))


def test_input_tensor_wrong_window():
    with pytest.raises(SchemaValidationError):
        validate_input_tensor(np.zeros((4, 167, 1), dtype=np.float32))


def test_input_tensor_wrong_rank():
    with pytest.raises(SchemaValidationError):
        validate_input_tensor(np.zeros((4, 168), dtype=np.float32))


def test_input_tensor_wrong_dtype():
    with pytest.raises(SchemaValidationError):
        validate_input_tensor(np.zeros((4, 168, 1), dtype=np.int64))


def test_input_tensor_non_finite():
    x = np.zeros((4, 168, 1), dtype=np.float32)
    x[0, 0, 0] = np.nan
    with pytest.raises(SchemaValidationError):
        validate_input_tensor(x)


def test_target_tensor_valid():
    validate_target_tensor(np.zeros((4, 24), dtype=np.float32))


def test_target_tensor_wrong_horizon():
    with pytest.raises(SchemaValidationError):
        validate_target_tensor(np.zeros((4, 23), dtype=np.float32))


def test_target_tensor_non_finite():
    y = np.zeros((4, 24), dtype=np.float32)
    y[0, 0] = np.inf
    with pytest.raises(SchemaValidationError):
        validate_target_tensor(y)


@requires_pandera
def test_window_metadata_valid():
    start, end = compute_window_timestamps("2015-01-01 00:00:00")
    df = pd.DataFrame(
        {"series_id": ["T1"], "window_start_ts": [start], "window_end_ts": [end]}
    )
    window_metadata_schema.validate(df)


@requires_pandera
def test_window_metadata_end_before_start_raises():
    df = pd.DataFrame(
        {
            "series_id": ["T1"],
            "window_start_ts": [pd.Timestamp("2015-01-02")],
            "window_end_ts": [pd.Timestamp("2015-01-01")],
        }
    )
    with pytest.raises(Exception):
        window_metadata_schema.validate(df)


def test_window_boundaries_span_input_plus_horizon():
    # 168 input + 24 horizon hourly => end - start == (168+24-1) hours.
    start, end = compute_window_timestamps("2015-01-01 00:00:00", 168, 24)
    assert start == pd.Timestamp("2015-01-01 00:00:00")
    assert end - start == pd.Timedelta(hours=168 + 24 - 1)