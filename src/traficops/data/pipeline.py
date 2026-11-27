"""End-to-end Phase 2 preprocessing pipeline (no model training).

Orchestration order (leakage-safe):
  load TSF -> validate -> per-series chronological split -> fit scaler on TRAIN
  only -> transform all splits -> per-series/per-split windowing.

Artifacts (scaler + config + window metadata) can be persisted for later phases.
Model training, MLflow, DVC, Airflow, serving and monitoring are out of scope here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from schemas.training_data import DEFAULT_FORECAST_HORIZON, DEFAULT_INPUT_WINDOW
from traficops.data.preprocess import ScalerBundle, fit_scaler, transform_series
from traficops.data.split import SeriesSplit, split_series
from traficops.data.tsf_loader import TSFData, load_tsf
from traficops.data.validate import validate_dataset
from traficops.data.windows import WindowSet, generate_split_windows
from traficops.utils.exceptions import DataValidationError
from traficops.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "data.yaml"


def load_data_config(path: str | Path | None = None) -> dict:
    """Load the data/windowing configuration from YAML."""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise DataValidationError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@dataclass
class PreprocessResult:
    """Container for all Phase 2 outputs."""

    metadata: pd.DataFrame
    series_length: int
    frequency: str
    splits: dict[str, SeriesSplit]
    scaler: ScalerBundle
    windows: dict[tuple[str, str], WindowSet]
    config: dict = field(default_factory=dict)

    def window_keys(self) -> list[tuple[str, str]]:
        return list(self.windows)

    def stack_split(
        self, split: str
    ) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
        """Stack independent windows of one split across series.

        Windows remain independent samples; ``series_ids`` labels each so no
        series boundary is lost. Returns (X, Y, series_ids, start_ts, end_ts).
        """
        xs, ys, ids, starts, ends = [], [], [], [], []
        for (series_id, sp), ws in self.windows.items():
            if sp != split:
                continue
            xs.append(ws.x)
            ys.append(ws.y)
            ids.extend([series_id] * len(ws))
            starts.append(ws.window_start_ts)
            ends.append(ws.window_end_ts)
        if not xs:
            raise DataValidationError(f"No windows for split {split!r}")
        return (
            np.concatenate(xs).astype(np.float32),
            np.concatenate(ys).astype(np.float32),
            ids,
            np.concatenate(starts),
            np.concatenate(ends),
        )

    def save_artifacts(self, out_dir: str | Path) -> None:
        """Persist scaler, config, and per-window metadata (no large arrays)."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.scaler.save(out_dir / "scaler.joblib")
        with (out_dir / "preprocess_config.yaml").open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.config, fh)
        rows = []
        for (series_id, split), ws in self.windows.items():
            for i in range(len(ws)):
                rows.append(
                    {
                        "series_id": series_id,
                        "split": split,
                        "window_start_ts": ws.window_start_ts[i],
                        "window_end_ts": ws.window_end_ts[i],
                    }
                )
        pd.DataFrame(rows).to_csv(out_dir / "window_metadata.csv", index=False)
        logger.info("Saved preprocessing artifacts to %s", out_dir)


def run_preprocessing(
    dataset_path: str | Path,
    config: dict | None = None,
    max_series: int | None = None,
) -> PreprocessResult:
    """Run the full Phase 2 preprocessing pipeline.

    Args:
        dataset_path: path to the ``.tsf`` file.
        config: optional config dict (defaults to configs/data.yaml).
        max_series: optional cap on series (testing aid).

    Returns:
        A :class:`PreprocessResult`.
    """
    config = config or load_data_config()
    input_window = int(config.get("windowing", {}).get("input_window", DEFAULT_INPUT_WINDOW))
    horizon = int(config.get("windowing", {}).get("forecast_horizon", DEFAULT_FORECAST_HORIZON))
    stride = int(config.get("windowing", {}).get("stride", 1))
    fractions = config.get("split", {"train": 0.70, "val": 0.15, "test": 0.15})
    method = config.get("scaling", {}).get("method", "standard")

    data: TSFData = load_tsf(dataset_path, max_series=max_series)
    validate_dataset(data, require_hourly=True)

    splits: dict[str, SeriesSplit] = {}
    train_arrays: list[np.ndarray] = []
    for name in data.series_names():
        series = data.get_series(name).rename(name)
        sp = split_series(series, fractions)
        splits[name] = sp
        train_arrays.append(sp.train.to_numpy(dtype=float))

    # Fit scaler on TRAIN only (leakage prevention).
    scaler = fit_scaler(train_arrays, method=method)

    # Transform then window each split independently.
    windows: dict[tuple[str, str], WindowSet] = {}
    for name, sp in splits.items():
        for split_name, raw in (
            ("train", sp.train),
            ("val", sp.val),
            ("test", sp.test),
        ):
            scaled = transform_series(scaler, raw).rename(name)
            ws = generate_split_windows(
                scaled,
                split_name=split_name,
                input_window=input_window,
                forecast_horizon=horizon,
                stride=stride,
            )
            windows[(name, split_name)] = ws

    logger.info(
        "Preprocessing done: %d series, %d window-sets, length=%d",
        len(splits),
        len(windows),
        data.series_length,
    )
    return PreprocessResult(
        metadata=data.metadata,
        series_length=data.series_length,
        frequency=data.frequency,
        splits=splits,
        scaler=scaler,
        windows=windows,
        config=config,
    )