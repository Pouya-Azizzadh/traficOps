"""Processed (cleaned + scaled) per-series schema layer.

Reuses the raw schema's timestamp rules and adds monotonic-time and finite-value
checks appropriate for the normalized, scaled observation table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from traficops.utils.exceptions import DataValidationError

try:  # pandera optional at import time
    import pandera.pandas as pa

    HAS_PANDERA = True
except ModuleNotFoundError:  # pragma: no cover
    pa = None  # type: ignore[assignment]
    HAS_PANDERA = False

processed_series_schema = (
    pa.DataFrameSchema(
        {
            "series_name": pa.Column(str, nullable=False),
            "timestamp": pa.Column("datetime64[ns]", nullable=False),
            "scaled_value": pa.Column(
                float,
                nullable=False,
                checks=[pa.Check(lambda s: np.isfinite(s.astype(float)))],
            ),
        },
        name="processed_series",
        strict=False,
    )
    if HAS_PANDERA
    else None
)


def validate_monotonic_per_series(df: pd.DataFrame) -> None:
    """Assert timestamps are strictly increasing within each series.

    Pandera validates column-level rules; per-group ordering is enforced here to
    avoid duplicating logic elsewhere.
    """
    for series_name, group in df.groupby("series_name", sort=False):
        ts = group["timestamp"].to_numpy()
        if len(ts) > 1 and not np.all(np.diff(ts.astype("datetime64[s]").astype(int)) > 0):
            raise DataValidationError(
                f"Series {series_name!r} timestamps are not strictly increasing"
            )