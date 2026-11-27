"""Training-sample schema layer.

Two complementary validation styles (per the approved design):

* Tabular window metadata is validated with Pandera (``window_metadata_schema``).
* PyTorch tensors are validated with LIGHTWEIGHT, explicit shape/dtype/finite
  checks (:func:`validate_input_tensor`, :func:`validate_target_tensor`). Pandera
  is intentionally NOT used for tensors. The checks are duck-typed so they work
  on ``torch.Tensor`` and ``numpy.ndarray`` WITHOUT importing torch (avoids heavy
  import side effects and circular imports).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from schemas.constants import DEFAULT_FORECAST_HORIZON, DEFAULT_INPUT_WINDOW
from traficops.utils.exceptions import SchemaValidationError

try:  # pandera optional at import time
    import pandera.pandas as pa

    HAS_PANDERA = True
except ModuleNotFoundError:  # pragma: no cover
    pa = None  # type: ignore[assignment]
    HAS_PANDERA = False

_ALLOWED_FLOAT_DTYPES = ("float32", "float64")


def _as_numpy(obj: Any) -> np.ndarray:
    """Best-effort conversion of a tensor/array-like to a numpy array."""
    if hasattr(obj, "detach"):  # torch.Tensor
        obj = obj.detach().cpu()
    if hasattr(obj, "numpy"):
        return np.asarray(obj.numpy())
    return np.asarray(obj)


def _validate_finite(array: np.ndarray, label: str) -> None:
    if not np.all(np.isfinite(array)):
        raise SchemaValidationError(f"{label} contains NaN or Inf values")


def validate_input_tensor(
    x: Any,
    input_window: int = DEFAULT_INPUT_WINDOW,
) -> None:
    """Validate an input window tensor with shape ``[batch, input_window, 1]``.

    Raises:
        SchemaValidationError: on wrong rank/shape, non-float dtype, or non-finite
            values.
    """
    arr = _as_numpy(x)
    expected = (input_window, 1)
    if arr.ndim != 3:
        raise SchemaValidationError(
            f"input tensor must be 3-D [batch, {input_window}, 1], got rank {arr.ndim}"
        )
    if arr.shape[1:] != expected:
        raise SchemaValidationError(
            f"input window shape must be [batch, {input_window}, 1], got {arr.shape}"
        )
    if str(arr.dtype) not in _ALLOWED_FLOAT_DTYPES:
        raise SchemaValidationError(
            f"input tensor dtype must be one of {_ALLOWED_FLOAT_DTYPES}, got {arr.dtype}"
        )
    _validate_finite(arr, "input tensor")


def validate_target_tensor(y: Any, forecast_horizon: int = DEFAULT_FORECAST_HORIZON) -> None:
    """Validate a target tensor with shape ``[batch, forecast_horizon]``.

    Raises:
        SchemaValidationError: on wrong rank/shape, non-float dtype, or non-finite
            values.
    """
    arr = _as_numpy(y)
    if arr.ndim != 2:
        raise SchemaValidationError(
            f"target tensor must be 2-D [batch, {forecast_horizon}], got rank {arr.ndim}"
        )
    if arr.shape[1] != forecast_horizon:
        raise SchemaValidationError(
            f"target horizon must be {forecast_horizon}, got {arr.shape[1]}"
        )
    if str(arr.dtype) not in _ALLOWED_FLOAT_DTYPES:
        raise SchemaValidationError(
            f"target tensor dtype must be one of {_ALLOWED_FLOAT_DTYPES}, got {arr.dtype}"
        )
    _validate_finite(arr, "target tensor")


# --- Tabular window metadata (Pandera) ----------------------------------------
window_metadata_schema = (
    pa.DataFrameSchema(
        {
            "series_id": pa.Column(str, nullable=False),
            "window_start_ts": pa.Column("datetime64[ns]", nullable=False),
            "window_end_ts": pa.Column("datetime64[ns]", nullable=False),
        },
        name="window_metadata",
        strict=False,
        checks=[
            pa.Check(
                lambda df: (df["window_end_ts"] > df["window_start_ts"]).all(),
                error="window_end_ts must be after window_start_ts",
            )
        ],
    )
    if HAS_PANDERA
    else None
)


def compute_window_timestamps(
    start: Any,
    input_window: int = DEFAULT_INPUT_WINDOW,
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    freq: str = "h",
):
    """Return ``(window_start_ts, window_end_ts)`` for a window.

    ``window_start_ts`` is the first input observation; ``window_end_ts`` is the
    last forecast target. Pure arithmetic so boundary preservation is testable
    without loading the dataset.
    """
    start = pd.Timestamp(start)
    window_start = start
    window_end = start + pd.Timedelta(hours=(input_window + forecast_horizon - 1))
    return window_start, window_end