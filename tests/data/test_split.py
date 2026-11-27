"""Tests for chronological per-series splitting and leakage boundaries."""

import numpy as np
import pandas as pd
import pytest

from traficops.data.split import split_indices, split_series
from traficops.utils.exceptions import DataValidationError


def test_split_indices_cover_all_and_ordered():
    n = 100
    idx = split_indices(n)
    train, val, test = idx["train"], idx["val"], idx["test"]
    assert train.start == 0
    assert test.stop == n
    assert train.stop == val.start
    assert val.stop == test.start
    # No overlap / full coverage.
    combined = list(train) + list(val) + list(test)
    assert combined == list(range(n))


def test_split_fractions_sums_to_one_enforced():
    with pytest.raises(DataValidationError):
        split_indices(100, {"train": 0.7, "val": 0.2, "test": 0.2})


def test_split_too_short_raises():
    with pytest.raises(DataValidationError):
        split_indices(5)


def test_split_series_chronological_no_leakage():
    idx = pd.date_range("2015-01-01", periods=100, freq="h")
    series = pd.Series(np.arange(100, dtype=float), index=idx, name="T1")
    sp = split_series(series)

    # Chronological: every train point precedes every val/test point.
    assert sp.train.index.max() < sp.val.index.min()
    assert sp.val.index.max() < sp.test.index.min()
    # No value overlap across splits.
    assert sp.train.values.max() < sp.val.values.min() < sp.test.values.min()
    # Full coverage, no duplication.
    total = len(sp.train) + len(sp.val) + len(sp.test)
    assert total == 100


def test_split_series_name_preserved():
    idx = pd.date_range("2015-01-01", periods=40, freq="h")
    series = pd.Series(np.zeros(40), index=idx, name="T42")
    sp = split_series(series)
    assert sp.series_name == "T42"