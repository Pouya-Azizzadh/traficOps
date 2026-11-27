"""Tests for the TSF loader: ids, timestamps, boundaries, length derivation."""

import numpy as np
import pandas as pd
import pytest

from traficops.data.tsf_loader import load_tsf
from traficops.utils.exceptions import DataValidationError


def test_load_preserves_ids_and_boundaries(write_tsf):
    path = write_tsf({"T1": [0.1, 0.2, 0.3, 0.4], "T2": [0.5, 0.6, 0.7, 0.8]})
    data = load_tsf(path)

    assert data.series_names() == ["T1", "T2"]
    assert data.series_length == 4  # derived, not hardcoded
    assert data.frequency == "hourly"
    # Each series keeps its own 4 observations (no merging across series).
    assert (data.metadata["series_length"] == 4).all()
    assert len(data.observations) == 8


def test_load_preserves_timestamps(write_tsf):
    path = write_tsf({"T1": [0.1, 0.2, 0.3]})
    data = load_tsf(path)
    s = data.get_series("T1")
    assert isinstance(s.index, pd.DatetimeIndex)
    assert s.index[0] == pd.Timestamp("2015-01-01 00:00:01")
    assert s.index[1] - s.index[0] == pd.Timedelta(hours=1)


def test_load_values_roundtrip(write_tsf):
    vals = [0.11, 0.22, 0.33]
    path = write_tsf({"T1": vals})
    data = load_tsf(path)
    np.testing.assert_allclose(data.get_series("T1").to_numpy(), vals)


def test_max_series_cap(write_tsf):
    path = write_tsf({f"T{i}": [0.1, 0.2, 0.3, 0.4] for i in range(5)})
    data = load_tsf(path, max_series=2)
    assert data.series_names() == ["T0", "T1"]


def test_inconsistent_lengths_raise(write_tsf):
    path = write_tsf({"T1": [0.1, 0.2, 0.3, 0.4], "T2": [0.5, 0.6, 0.7]}, equallength=False)
    with pytest.raises(DataValidationError):
        load_tsf(path)


def test_malformed_line_raises(tmp_path):
    path = tmp_path / "bad.tsf"
    path.write_text("@data\nT1:2015-01-01 00-00-01:0.1,0.2\nBADLINE\n", encoding="utf-8")
    # First line valid; second malformed (no colons) -> error.
    with pytest.raises(DataValidationError):
        load_tsf(path)


def test_missing_file_raises(tmp_path):
    with pytest.raises(DataValidationError):
        load_tsf(tmp_path / "nope.tsf")


def test_unknown_series_raises(write_tsf):
    path = write_tsf({"T1": [0.1, 0.2, 0.3]})
    data = load_tsf(path)
    with pytest.raises(DataValidationError):
        data.get_series("T404")