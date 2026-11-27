"""Centralized exception hierarchy."""

from __future__ import annotations


class TrafficMLOpsError(Exception):
    """Base exception for the application."""


class DataValidationError(TrafficMLOpsError):
    """Raised when raw/processed data fails schema validation."""


class SchemaValidationError(TrafficMLOpsError):
    """Raised when a tensor/sample fails explicit shape/dtype/finite checks."""


class ConfigError(TrafficMLOpsError):
    """Raised on invalid configuration."""