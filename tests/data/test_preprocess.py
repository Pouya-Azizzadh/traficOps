"""Tests for train-only scaling and leakage prevention."""

import numpy as np
import pandas as pd
import pytest

from traficops.data.preprocess import (
    ScalerBundle,
    fit_scaler,
    transform_series,
)
from traficops.utils.exceptions import DataValidationError


def test_scaler_fit_uses_train_only():
    # Train has mean 0, val/test have very different means.
    train = np.array([-1.0, 0.0, 1.0])
    val = np.array([100.0, 200.0, 300.0])
    bundle = fit_scaler([train])
    # Scaler statistics must reflect TRAIN, not val (no leakage).
    np.testing.assert_allclose(bundle.scaler.mean_, [0.0])
    # Transforming val uses train stats -> large standardized values.
    idx = pd.date_range("2015-01-01", periods=3, freq="h")
    out = transform_series(bundle, pd.Series(val, index=idx, name="T"))
    assert np.all(np.abs(out.to_numpy()) > 1.0)


def test_transform_preserves_index_and_name():
    train = np.array([0.0, 1.0, 2.0])
    bundle = fit_scaler([train])
    idx = pd.date_range("2015-01-01", periods=3, freq="h")
    s = pd.Series([1.0, 2.0, 3.0], index=idx, name="T9")
    out = transform_series(bundle, s)
    assert out.name == "T9"
    assert (out.index == idx).all()


def test_unsupported_method_raises():
    with pytest.raises(DataValidationError):
        fit_scaler([np.array([1.0, 2.0])], method="minmax")


def test_empty_train_raises():
    with pytest.raises(DataValidationError):
        fit_scaler([np.array([])])


def test_save_load_roundtrip(tmp_path):
    bundle = fit_scaler([np.array([0.0, 1.0, 2.0])])
    p = tmp_path / "scaler.joblib"
    bundle.save(p)
    loaded = ScalerBundle.load(p)
    np.testing.assert_allclose(loaded.scaler.mean_, bundle.scaler.mean_)
    assert loaded.method == bundle.method