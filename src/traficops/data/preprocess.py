"""Preprocessing: train-only scaling with artifact persistence.

A single ``StandardScaler`` is fit on the POOLED TRAINING observations only and
then applied to validation/test. Fitting on train only prevents data leakage.

Note: pooling training observations to fit one scaler does NOT concatenate series
into a continuous series — it only estimates normalization statistics. Windows
themselves are generated per series (see windows.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from traficops.utils.exceptions import DataValidationError


@dataclass
class ScalerBundle:
    """Fitted scaler plus the config needed to reproduce it."""

    scaler: StandardScaler
    method: str

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"scaler": self.scaler, "method": self.method}, path)

    @staticmethod
    def load(path: str | Path) -> "ScalerBundle":
        payload = joblib.load(Path(path))
        return ScalerBundle(scaler=payload["scaler"], method=payload["method"])


def fit_scaler(train_values: list[np.ndarray] | np.ndarray, method: str = "standard") -> ScalerBundle:
    """Fit a scaler on TRAINING data only.

    Args:
        train_values: a sequence of 1-D training arrays (one per series) OR a 2-D
            array of shape ``(n_samples, n_features)``.
        method: only ``"standard"`` is supported.

    Raises:
        DataValidationError: on unsupported method or empty input.
    """
    if method != "standard":
        raise DataValidationError(f"Unsupported scaling method: {method!r}")

    if isinstance(train_values, np.ndarray) and train_values.ndim == 2:
        stacked = train_values
    else:
        arrays = [np.asarray(a, dtype=float).reshape(-1) for a in train_values]
        arrays = [a for a in arrays if a.size > 0]
        if not arrays:
            raise DataValidationError("No training values to fit scaler")
        stacked = np.concatenate(arrays).reshape(-1, 1)

    if stacked.size == 0:
        raise DataValidationError("No training values to fit scaler")

    scaler = StandardScaler()
    scaler.fit(stacked)
    return ScalerBundle(scaler=scaler, method=method)


def transform_series(bundle: ScalerBundle, series: pd.Series) -> pd.Series:
    """Apply the fitted scaler to a single series, preserving its index."""
    values = series.to_numpy(dtype=float).reshape(-1, 1)
    scaled = bundle.scaler.transform(values).reshape(-1)
    out = pd.Series(scaled, index=series.index, name=series.name)
    return out