"""Schema-driven dataset validation.

All checks are delegated to the shared schema layer (``schemas``) — no validation
logic is re-implemented here. This module only orchestrates the schema checks and
raises a domain-specific exception on failure.
"""

from __future__ import annotations

from schemas.processed_data import validate_monotonic_per_series
from schemas.raw_data import (
    derive_series_length,
    observations_schema,
    series_metadata_schema,
    validate_observations_match_metadata,
)
from traficops.data.tsf_loader import TSFData
from traficops.utils.exceptions import DataValidationError
from traficops.utils.logging import get_logger

logger = get_logger(__name__)


def validate_dataset(data: TSFData, require_hourly: bool = True) -> TSFData:
    """Validate a parsed dataset against the shared schemas.

    Checks (all via ``schemas``):
      * metadata schema (series_name, start_timestamp, frequency, length)
      * observation schema (finite numeric values, no NaN/Inf)
      * consistent series length (derived, not hardcoded)
      * observation counts match declared lengths (boundaries preserved)
      * per-series strictly increasing timestamps
      * optional: frequency is hourly

    Returns:
        The same :class:`TSFData` (for chaining).

    Raises:
        DataValidationError: on any schema/consistency failure.
    """
    try:
        series_metadata_schema.validate(data.metadata)
        observations_schema.validate(data.observations)
    except Exception as exc:  # pandera raises SchemaError(s)
        raise DataValidationError(f"Dataset schema validation failed: {exc}") from exc

    # Re-derive length and assert consistency (defensive; loader already did).
    derived = derive_series_length(data.metadata["series_length"].tolist())
    if derived != data.series_length:
        raise DataValidationError(
            f"Derived series length {derived} != declared {data.series_length}"
        )

    validate_observations_match_metadata(data.observations, data.metadata)

    # Per-series monotonic timestamps (boundaries + ordering).
    validate_monotonic_per_series(data.observations)

    if require_hourly and (data.frequency != "hourly"):
        raise DataValidationError(f"Expected hourly frequency, got {data.frequency!r}")

    logger.info(
        "Dataset validated: %d series, length=%d, freq=%s",
        len(data.metadata),
        data.series_length,
        data.frequency,
    )
    return data