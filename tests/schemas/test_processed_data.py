"""Tests for the processed-data schema layer."""

import numpy as np
import pandas as pd
import pytest

from schemas.processed_data import (
    HAS_PANDERA,
    processed_series_schema,
    validate_monotonic_per_series,
)
from traficops.utils.exceptions import DataValidationError

requires_pandera = pytest.mark.skipif(not HAS_PANDERA, reason="pandera not installed")


def _valid():
    return pd.DataFrame(
        {
            "series_name": ["T1"] * 3,
            "timestamp": list(pd.date_range("2015-01-01", periods=3, freq="h")),
            "scaled_value": [-1.0, 0.0, 1.0],
        }
    )


@requires_pandera
def test_processed_schema_valid():
    processed_series_schema.validate(_valid())


@requires_pandera
def test_processed_schema_rejects_nan():
    df = _valid()
    df.loc[0, "scaled_value"] = np.nan
    with pytest.raises(Exception):
        processed_series_schema.validate(df)


@requires_pandera
def test_processed_schema_rejects_inf():
    df = _valid()
    df.loc[0, "scaled_value"] = np.inf
    with pytest.raises(Exception):
        processed_series_schema.validate(df)


def test_monotonic_ok():
    validate_monotonic_per_series(_valid())


def test_monotonic_violation_raises():
    df = _valid()
    df.loc[0, "timestamp"] = pd.Timestamp("2015-01-01 02:00:00")
    with pytest.raises(DataValidationError):
        validate_monotonic_per_series(df)