"""Shared, dependency-free constants.

Kept in a separate module (no pandera/torch imports) so lightweight consumers
like the Pydantic prediction contracts can import them without pulling in heavy
dependencies.
"""

from __future__ import annotations

# Defaults only — effective values come from configs/data.yaml at runtime.
DEFAULT_INPUT_WINDOW = 168
DEFAULT_FORECAST_HORIZON = 24
DEFAULT_FREQ = "h"
VALID_FREQUENCIES: tuple[str, ...] = ("hourly",)