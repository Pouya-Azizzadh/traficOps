"""Convert Phase 2 window arrays into PyTorch DataLoaders.

Reuses ``PreprocessResult.stack_split`` so no windowing logic is duplicated.
Each window is an independent sample; ``series_ids`` are carried alongside for
per-series evaluation (series boundaries are never merged).
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from traficops.data.pipeline import PreprocessResult


def make_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int = 42,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """Build a DataLoader from stacked window arrays.

    Args:
        x: ``[N, input_window, 1]`` float array.
        y: ``[N, forecast_horizon]`` float array.
        batch_size: samples per batch.
        shuffle: shuffle samples (only ever True for training).
        seed: seed for the shuffling generator (reproducibility).
        generator: optional pre-built generator (takes precedence over seed).
    """
    x_t = torch.as_tensor(np.asarray(x, dtype=np.float32))
    y_t = torch.as_tensor(np.asarray(y, dtype=np.float32))
    dataset = TensorDataset(x_t, y_t)
    if generator is None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        drop_last=False,
    )


def loaders_from_result(
    result: PreprocessResult,
    batch_size: int,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build (train, val, test) DataLoaders from a :class:`PreprocessResult`.

    Only the training loader is shuffled; val/test are deterministic.
    """
    generator = torch.Generator()
    generator.manual_seed(int(seed))

    def _loader(split: str, shuffle: bool) -> DataLoader:
        x, y, *_ = result.stack_split(split)
        return make_loader(
            x, y, batch_size=batch_size, shuffle=shuffle, seed=seed, generator=generator
        )

    return _loader("train", True), _loader("val", False), _loader("test", False)