"""Raw TSF schema layer.

Two SEPARATE concerns are modeled here (requirement: keep raw metadata separate
from the normalized observation table):

* ``series_metadata_schema`` — one row per series: id, start timestamp,
  frequency, length.
* ``observations_schema`` — the normalized long table: series_name, timestamp,
  value.

Timestamp parsing uses an EXPLICIT format list with fallback. Naive inference is
deliberately avoided because ``pd.to_datetime("2015-01-01 00-00-01")`` is
misread as a UTC-offset timestamp. The real TSF time component uses dashes
(``HH-MM-SS``).

Series length is NEVER hardcoded: use :func:`derive_series_length` to compute it
from the data and assert cross-series consistency.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from schemas.constants import VALID_FREQUENCIES
from traficops.utils.exceptions import DataValidationError

try:  # pandera is optional at import time so non-schema helpers stay usable
    import pandera.pandas as pa

    HAS_PANDERA = True
except ModuleNotFoundError:  # pragma: no cover
    pa = None  # type: ignore[assignment]
    HAS_PANDERA = False

# Explicit formats only. Order matters: first match wins. Never use bare inference.
TIMESTAMP_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d %H-%M-%S",  # actual Monash TSF format (e.g. 2015-01-01 00-00-01)
    "%Y-%m-%d %H:%M:%S",  # ISO-like fallback
)


def parse_start_timestamp(raw: str) -> pd.Timestamp:
    """Parse a raw TSF start timestamp using explicit formats.

    Raises:
        DataValidationError: if the value matches none of the explicit formats.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise DataValidationError(f"Empty/invalid start timestamp: {raw!r}")
    text = raw.strip()
    for fmt in TIMESTAMP_FORMATS:
        try:
            return pd.Timestamp(pd.to_datetime(text, format=fmt))
        except (ValueError, TypeError):
            continue
    raise DataValidationError(
        f"Start timestamp {raw!r} does not match any known format {TIMESTAMP_FORMATS}"
    )


# --- Metadata schema (one row per series) -------------------------------------
series_metadata_schema = (
    pa.DataFrameSchema(
        {
            "series_name": pa.Column(str, nullable=False, unique=True),
            "start_timestamp": pa.Column("datetime64[ns]", nullable=False),
            "frequency": pa.Column(str, pa.Check.isin(list(VALID_FREQUENCIES))),
            "series_length": pa.Column(int, pa.Check.greater_than(0)),
        },
        name="series_metadata",
        strict=False,
    )
    if HAS_PANDERA
    else None
)


# --- Normalized observation table (long format) -------------------------------
observations_schema = (
    pa.DataFrameSchema(
        {
            "series_name": pa.Column(str, nullable=False),
            "timestamp": pa.Column("datetime64[ns]", nullable=False),
            "value": pa.Column(
                float,
                nullable=False,
                checks=[pa.Check(lambda s: np.isfinite(s.astype(float)))],
            ),
        },
        name="observations",
        strict=False,
    )
    if HAS_PANDERA
    else None
)


def derive_series_length(lengths: Sequence[int]) -> int:
    """Return the single common series length, asserting consistency.

    Raises:
        DataValidationError: if lengths are empty or inconsistent across series.
    """
    if not lengths:
        raise DataValidationError("Cannot derive series length from empty input")
    unique = set(int(x) for x in lengths)
    if len(unique) != 1:
        raise DataValidationError(
            f"Inconsistent series lengths detected: {sorted(unique)[:10]}"
            f" ({len(unique)} distinct values)"
        )
    return unique.pop()


def validate_observations_match_metadata(
    observations: pd.DataFrame,
    metadata: pd.DataFrame,
) -> None:
    """Assert each series' observation count equals its declared length.

    This proves series boundaries are preserved (no truncation / no merging).
    """
    counts = observations.groupby("series_name").size()
    declared = metadata.set_index("series_name")["series_length"]
    for series_name, expected in declared.items():
        actual = int(counts.get(series_name, 0))
        if actual != int(expected):
            raise DataValidationError(
                f"Series {series_name!r} has {actual} observations but metadata "
                f"declares {expected}"
            )