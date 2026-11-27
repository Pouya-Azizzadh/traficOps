"""Sliding-window generation (per series, per split).

Windows are generated INDEPENDENTLY for each series and within each split, so no
window ever crosses a series boundary or a split boundary (leakage prevention).

Configuration (defaults from configs/data.yaml):
  * input window: 168 observations
  * forecast horizon: 24 observations
  * stride: 1

Outputs are validated with the shared tensor schemas (``schemas.training_data``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from schemas.training_data import (
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_INPUT_WINDOW,
    validate_input_tensor,
    validate_target_tensor,
)
from traficops.utils.exceptions import DataValidationError


@dataclass
class WindowSet:
    """Windows for one (series, split) pair."""

    series_id: str
    split: str
    x: np.ndarray  # [n_windows, input_window, 1]
    y: np.ndarray  # [n_windows, forecast_horizon]
    window_start_ts: np.ndarray  # datetime64[ns], per window
    window_end_ts: np.ndarray  # datetime64[ns], per window

    def __len__(self) -> int:
        return int(self.x.shape[0])


def make_windows(
    values: np.ndarray,
    input_window: int = DEFAULT_INPUT_WINDOW,
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate sliding windows over a 1-D array.

    Returns:
        (x, y, start_indices) where ``x`` is ``[n, input_window, 1]`` and ``y`` is
        ``[n, forecast_horizon]``.

    Raises:
        DataValidationError: if the series is shorter than input+horizon.
    """
    values = np.asarray(values, dtype=float).reshape(-1)
    span = input_window + forecast_horizon
    if values.size < span:
        raise DataValidationError(
            f"Series length {values.size} < required span {span} "
            f"(input {input_window} + horizon {forecast_horizon})"
        )

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    starts: list[int] = []
    last_start = values.size - span
    for start in range(0, last_start + 1, stride):
        x = values[start : start + input_window].reshape(input_window, 1)
        y = values[start + input_window : start + span]
        xs.append(x)
        ys.append(y)
        starts.append(start)

    x_arr = np.stack(xs).astype(np.float32)
    y_arr = np.stack(ys).astype(np.float32)
    return x_arr, y_arr, np.asarray(starts, dtype=np.int64)


def generate_split_windows(
    series: pd.Series,
    split_name: str,
    input_window: int = DEFAULT_INPUT_WINDOW,
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    stride: int = 1,
) -> WindowSet:
    """Generate windows for a single series/split, with timestamps.

    The split's own length bounds the windows, so no window crosses into another
    split. Series id and window start/end timestamps are preserved.
    """
    values = series.to_numpy(dtype=float)
    x, y, starts = make_windows(values, input_window, forecast_horizon, stride)

    # Validate shapes/dtype/finite via shared tensor schemas.
    validate_input_tensor(x, input_window=input_window)
    validate_target_tensor(y, forecast_horizon=forecast_horizon)

    index = series.index
    win_start = index[starts]
    win_end = index[starts + input_window + forecast_horizon - 1]

    series_id = str(series.name) if series.name is not None else "series"
    return WindowSet(
        series_id=series_id,
        split=split_name,
        x=x,
        y=y,
        window_start_ts=win_start.to_numpy(),
        window_end_ts=win_end.to_numpy(),
    )