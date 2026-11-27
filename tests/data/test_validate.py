"""Tests for schema-driven dataset validation."""

import numpy as np
import pandas as pd
import pytest

from traficops.data.tsf_loader import load_tsf
from traficops.data.validate import validate_dataset
from traficops.utils.exceptions import DataValidationError


def test_valid_dataset_passes(write_tsf):
    path = write_tsf({"T1": [0.1, 0.2, 0.3, 0.4], "T2": [0.4, 0.3, 0.2, 0.1]})
    data = load_tsf(path)
    assert validate_dataset(data) is data


def test_nan_in_observations_raises(write_tsf):
    path = write_tsf({"T1": [0.1, 0.2, 0.3, 0.4]})
    data = load_tsf(path)
    data.observations.loc[0, "value"] = np.nan
    with pytest.raises(DataValidationError):
        validate_dataset(data)


def test_inf_in_observations_raises(write_tsf):
    path = write_tsf({"T1": [0.1, 0.2, 0.3, 0.4]})
    data = load_tsf(path)
    data.observations.loc[0, "value"] = np.inf
    with pytest.raises(DataValidationError):
        validate_dataset(data)


def test_non_hourly_frequency_raises(write_tsf):
    path = write_tsf({"T1": [0.1, 0.2, 0.3, 0.4]}, frequency="daily")
    data = load_tsf(path)
    with pytest.raises(DataValidationError):
        validate_dataset(data, require_hourly=True)


def test_length_mismatch_raises(write_tsf):
    path = write_tsf({"T1": [0.1, 0.2, 0.3, 0.4]})
    data = load_tsf(path)
    # Corrupt declared length -> boundary check must fail.
    data.metadata.loc[0, "series_length"] = 999
    with pytest.raises(DataValidationError):
        validate_dataset(data)


def test_non_monotonic_timestamps_raises(write_tsf):
    path = write_tsf({"T1": [0.1, 0.2, 0.3]})
    data = load_tsf(path)
    # Break ordering within the single series.
    ts = data.observations["timestamp"].to_numpy().copy()
    ts[0], ts[1] = ts[1], ts[0]
    data.observations["timestamp"] = ts
    with pytest.raises(DataValidationError):
        validate_dataset(data)