"""Chronological per-series train/validation/test splitting.

Each series is split independently and chronologically (no shuffling) to avoid
data leakage. A window never crosses a split boundary (enforced in windows.py by
windowing each split separately).

Default fractions: Train 70% / Validation 15% / Test 15%.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from traficops.utils.exceptions import DataValidationError

DEFAULT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


@dataclass
class SeriesSplit:
    """Chronological split of a single series."""

    series_name: str
    train: pd.Series
    val: pd.Series
    test: pd.Series

    def boundaries(self) -> dict[str, tuple]:
        """Return (start_ts, end_ts) per split for boundary assertions."""

        def _b(s: pd.Series) -> tuple:
            return (s.index.min(), s.index.max())

        return {"train": _b(self.train), "val": _b(self.val), "test": _b(self.test)}


def _validate_fractions(fractions: dict[str, float]) -> None:
    keys = set(fractions)
    if keys != {"train", "val", "test"}:
        raise DataValidationError(f"fractions must define train/val/test, got {keys}")
    total = sum(fractions.values())
    if abs(total - 1.0) > 1e-9:
        raise DataValidationError(f"fractions must sum to 1.0, got {total}")


def split_indices(n: int, fractions: dict[str, float] | None = None) -> dict[str, range]:
    """Compute non-overlapping chronological index ranges for a length ``n``.

    Returns:
        Mapping split name -> ``range`` of positional indices. Ranges are
        contiguous, ordered train < val < test, and together cover ``range(n)``.
    """
    fractions = fractions or DEFAULT_FRACTIONS
    _validate_fractions(fractions)

    n_train = int(n * fractions["train"])
    n_val = int(n * fractions["val"])
    # Remainder goes to test so the three splits always cover all n points.
    n_test = n - n_train - n_val
    if n_train <= 0 or n_val <= 0 or n_test <= 0:
        raise DataValidationError(
            f"Series too short (n={n}) for fractions {fractions}"
        )

    return {
        "train": range(0, n_train),
        "val": range(n_train, n_train + n_val),
        "test": range(n_train + n_val, n),
    }


def split_series(
    series: pd.Series,
    fractions: dict[str, float] | None = None,
) -> SeriesSplit:
    """Chronologically split one series (indexed by timestamp).

    Raises:
        DataValidationError: if the series is too short for the fractions.
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        series = series.copy()
        series.index = pd.to_datetime(series.index)

    idx = split_indices(len(series), fractions)
    name = series.name if series.name is not None else "series"
    return SeriesSplit(
        series_name=str(name),
        train=series.iloc[idx["train"]],
        val=series.iloc[idx["val"]],
        test=series.iloc[idx["test"]],
    )