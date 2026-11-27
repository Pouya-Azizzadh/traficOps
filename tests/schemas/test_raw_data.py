"""Tests for the raw TSF schema layer.

Non-pandera helpers (timestamp parsing, length derivation, boundary checks) run
always. Pandera ``.validate`` tests are skipped cleanly if pandera is absent.
"""

import numpy as np
import pandas as pd
import pytest

from schemas.raw_data import (
    HAS_PANDERA,
    derive_series_length,
    observations_schema,
    parse_start_timestamp,
    series_metadata_schema,
    validate_observations_match_metadata,
)
from traficops.utils.exceptions import DataValidationError

requires_pandera = pytest.mark.skipif(not HAS_PANDERA, reason="pandera not installed")


def _valid_metadata():
    return pd.DataFrame(
        {
            "series_name": ["T1", "T2"],
            "start_timestamp": pd.to_datetime(
                ["2015-01-01 00:00:01", "2015-01-01 00:00:01"], format="%Y-%m-%d %H:%M:%S"
            ),
            "frequency": ["hourly", "hourly"],
            "series_length": [3, 3],
        }
    )


def _valid_observations():
    return pd.DataFrame(
        {
            "series_name": ["T1"] * 3 + ["T2"] * 3,
            "timestamp": list(pd.date_range("2015-01-01", periods=3, freq="h")) * 2,
            "value": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        }
    )


def test_parse_real_tsf_timestamp():
    # Actual dataset uses dash-separated time; must NOT be read as a UTC offset.
    ts = parse_start_timestamp("2015-01-01 00-00-01")
    assert ts == pd.Timestamp("2015-01-01 00:00:01")


def test_parse_iso_fallback():
    ts = parse_start_timestamp("2015-01-01 00:00:01")
    assert ts == pd.Timestamp("2015-01-01 00:00:01")


def test_parse_malformed_timestamp_raises():
    with pytest.raises(DataValidationError):
        parse_start_timestamp("not-a-timestamp")
    with pytest.raises(DataValidationError):
        parse_start_timestamp("")


@requires_pandera
def test_metadata_schema_valid():
    series_metadata_schema.validate(_valid_metadata())


@requires_pandera
def test_metadata_schema_invalid_frequency():
    df = _valid_metadata()
    df.loc[0, "frequency"] = "daily"
    with pytest.raises(Exception):
        series_metadata_schema.validate(df)


@requires_pandera
def test_metadata_schema_duplicate_series_name():
    df = _valid_metadata()
    df.loc[1, "series_name"] = "T1"
    with pytest.raises(Exception):
        series_metadata_schema.validate(df)


@requires_pandera
def test_metadata_schema_inconsistent_length_not_here():
    # length consistency is enforced by derive_series_length, not the row schema
    df = _valid_metadata()
    df.loc[1, "series_length"] = 11
    series_metadata_schema.validate(df)  # row-level schema still valid


@requires_pandera
def test_observations_schema_valid():
    observations_schema.validate(_valid_observations())


@requires_pandera
def test_observations_schema_rejects_nan():
    df = _valid_observations()
    df.loc[0, "value"] = np.nan
    with pytest.raises(Exception):
        observations_schema.validate(df)


@requires_pandera
def test_observations_schema_rejects_inf():
    df = _valid_observations()
    df.loc[0, "value"] = np.inf
    with pytest.raises(Exception):
        observations_schema.validate(df)


def test_derive_series_length_consistent():
    assert derive_series_length([17544, 17544, 17544]) == 17544


def test_derive_series_length_inconsistent_raises():
    with pytest.raises(DataValidationError):
        derive_series_length([100, 101])
    with pytest.raises(DataValidationError):
        derive_series_length([])


def test_observations_match_metadata_ok():
    validate_observations_match_metadata(_valid_observations(), _valid_metadata())


def test_observations_match_metadata_mismatch_raises():
    meta = _valid_metadata()
    meta.loc[0, "series_length"] = 999
    with pytest.raises(DataValidationError):
        validate_observations_match_metadata(_valid_observations(), meta)