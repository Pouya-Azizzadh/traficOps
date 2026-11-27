"""Schema layer: single source of validation truth.

Imports are LAZY (PEP 562) so that:

* importing ``schemas`` never pulls heavy/optional dependencies (pandera) unless
  a pandera-backed schema is actually accessed;
* there are no circular imports (submodules never import this package).

Usage: ``from schemas import parse_start_timestamp`` or
``from schemas.raw_data import parse_start_timestamp`` — both work.
"""

from __future__ import annotations

from typing import Any

# Map of exported name -> submodule that defines it.
_EXPORTS: dict[str, str] = {
    # constants (dependency-free)
    "DEFAULT_INPUT_WINDOW": "schemas.constants",
    "DEFAULT_FORECAST_HORIZON": "schemas.constants",
    "VALID_FREQUENCIES": "schemas.constants",
    # raw (pandera)
    "TIMESTAMP_FORMATS": "schemas.raw_data",
    "parse_start_timestamp": "schemas.raw_data",
    "series_metadata_schema": "schemas.raw_data",
    "observations_schema": "schemas.raw_data",
    "derive_series_length": "schemas.raw_data",
    "validate_observations_match_metadata": "schemas.raw_data",
    # processed (pandera)
    "processed_series_schema": "schemas.processed_data",
    "validate_monotonic_per_series": "schemas.processed_data",
    # training (pandera + lightweight tensor checks)
    "validate_input_tensor": "schemas.training_data",
    "validate_target_tensor": "schemas.training_data",
    "window_metadata_schema": "schemas.training_data",
    "compute_window_timestamps": "schemas.training_data",
    # prediction (pydantic)
    "PredictRequest": "schemas.prediction",
    "PredictResponse": "schemas.prediction",
    # evaluation (pydantic)
    "ForecastMetrics": "schemas.evaluation",
    "EvaluationResult": "schemas.evaluation",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_path = _EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module 'schemas' has no attribute {name!r}")
    import importlib

    module = importlib.import_module(module_path)
    return getattr(module, name)


def __dir__() -> list[str]:
    return sorted(__all__)