"""Monash TSF loader.

Parses the actual ``.tsf`` format WITHOUT losing series identifiers, start
timestamps, or series boundaries. Each series is kept independent — series are
never concatenated into one continuous series.

The parser is dependency-light (pandas + stdlib) so it works without ``aeon``.
The public surface (:class:`TSFData`) is intentionally small so an ``aeon``-based
loader can be dropped in later without changing downstream code.

TSF data line format (3 colon-separated fields)::

    series_name:start_timestamp:v1,v2,v3,...

The time component of ``start_timestamp`` uses dashes (``HH-MM-SS``); parsing is
delegated to :func:`schemas.raw_data.parse_start_timestamp` (explicit formats,
never naive inference).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from schemas.raw_data import (
    derive_series_length,
    parse_start_timestamp,
    validate_observations_match_metadata,
)
from traficops.utils.exceptions import DataValidationError

OBS_COLUMNS = ["series_name", "timestamp", "value"]
META_COLUMNS = ["series_name", "start_timestamp", "frequency", "series_length"]


@dataclass
class TSFData:
    """Container for parsed TSF data (normalized long form)."""

    metadata: pd.DataFrame
    observations: pd.DataFrame
    series_length: int
    frequency: str

    def series_names(self) -> list[str]:
        return self.metadata["series_name"].tolist()

    def get_series(self, series_name: str) -> pd.Series:
        """Return one series as a ``pd.Series`` indexed by timestamp.

        Raises:
            DataValidationError: if the series id is unknown.
        """
        sub = self.observations.loc[self.observations["series_name"] == series_name]
        if sub.empty:
            raise DataValidationError(f"Unknown series id: {series_name!r}")
        return sub.set_index("timestamp")["value"].sort_index()


def _parse_header(header_lines: list[str]) -> str:
    for line in header_lines:
        if line.lower().startswith("@frequency"):
            parts = line.split(None, 1)
            if len(parts) == 2:
                return parts[1].strip()
    return "hourly"


def _parse_data_line(line: str) -> tuple[str, pd.Timestamp, np.ndarray]:
    """Parse one TSF data line into (series_name, start_ts, values)."""
    parts = line.split(":", 2)
    if len(parts) != 3:
        raise DataValidationError(f"Malformed TSF data line (expected 3 fields): {line[:60]!r}")
    name, ts_raw, values_raw = parts
    name = name.strip()
    if not name:
        raise DataValidationError("Empty series name in TSF data line")
    start_ts = parse_start_timestamp(ts_raw)
    values = np.asarray([float(v) for v in values_raw.split(",") if v != ""], dtype=float)
    if values.size == 0:
        raise DataValidationError(f"Series {name!r} has no observations")
    return name, start_ts, values


def load_tsf(path: str | Path, max_series: int | None = None) -> TSFData:
    """Load a Monash TSF file into a :class:`TSFData`.

    Args:
        path: path to the ``.tsf`` file.
        max_series: optional cap on number of series to parse (testing aid).

    Returns:
        Parsed, normalized dataset.

    Raises:
        DataValidationError: on malformed lines or inconsistent series lengths.
    """
    path = Path(path)
    if not path.exists():
        raise DataValidationError(f"TSF file not found: {path}")

    header_lines: list[str] = []
    meta_rows: list[dict] = []
    obs_frames: list[pd.DataFrame] = []
    length_votes: list[int] = []
    frequency = "hourly"
    data_started = False

    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not data_started:
                if line.strip().lower() == "@data":
                    data_started = True
                    frequency = _parse_header(header_lines)
                    continue
                header_lines.append(line)
                continue
            if not line.strip():
                continue

            name, start_ts, values = _parse_data_line(line)
            length_votes.append(int(values.size))

            # Timestamps for this series: start + hourly offsets (per series).
            stamps = pd.date_range(start=start_ts, periods=values.size, freq="h")
            obs_frames.append(
                pd.DataFrame(
                    {
                        "series_name": name,
                        "timestamp": stamps,
                        "value": values,
                    }
                )
            )
            meta_rows.append(
                {
                    "series_name": name,
                    "start_timestamp": start_ts,
                    "frequency": frequency,
                    "series_length": int(values.size),
                }
            )

            if max_series is not None and len(meta_rows) >= max_series:
                break

    if not meta_rows:
        raise DataValidationError(f"No series found in TSF file: {path}")

    # Derive (never hardcode) the common series length and validate consistency.
    series_length = derive_series_length(length_votes)

    metadata = pd.DataFrame(meta_rows, columns=META_COLUMNS)
    observations = pd.concat(obs_frames, ignore_index=True)[OBS_COLUMNS]

    # Prove series boundaries are preserved: counts match declared lengths.
    validate_observations_match_metadata(observations, metadata)

    return TSFData(
        metadata=metadata,
        observations=observations,
        series_length=series_length,
        frequency=frequency,
    )