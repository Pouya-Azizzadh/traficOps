"""End-to-end Phase 2 integration tests (synthetic + optional real dataset)."""

import numpy as np
import pytest

from traficops.data.pipeline import run_preprocessing

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _config():
    return {
        "windowing": {"input_window": 4, "forecast_horizon": 2, "stride": 1},
        "split": {"train": 0.70, "val": 0.15, "test": 0.15},
        "scaling": {"method": "standard"},
    }


def _series(offset):
    return [offset + i * 0.01 for i in range(40)]


def test_pipeline_end_to_end_synthetic(write_tsf):
    path = write_tsf({"T1": _series(0), "T2": _series(100), "T3": _series(200)})
    result = run_preprocessing(path, config=_config())

    # Structure preserved: 3 independent series, derived length.
    assert result.series_length == 40
    assert set(result.splits) == {"T1", "T2", "T3"}
    assert len(result.windows) == 9  # 3 series x 3 splits

    # No concatenation: stacking keeps per-window series labels.
    X, Y, ids, starts, ends = result.stack_split("train")
    assert X.shape[1:] == (4, 1)
    assert Y.shape[1] == 2
    assert set(ids) == {"T1", "T2", "T3"}
    assert len(ids) == X.shape[0]

    # Per-series window counts follow the formula n_split - span + 1.
    for name, sp in result.splits.items():
        n_train = len(sp.train)
        expected = n_train - (4 + 2) + 1
        assert len(result.windows[(name, "train")]) == expected


def test_pipeline_no_leakage_scaler_on_train_only(write_tsf):
    raw = {"T1": _series(0), "T2": _series(100)}
    path = write_tsf(raw)
    result = run_preprocessing(path, config=_config())

    # Pooled TRAIN mean (first 70% of each series) must equal the fitted mean.
    train_vals = np.concatenate([np.asarray(v[:28], dtype=float) for v in raw.values()])
    np.testing.assert_allclose(result.scaler.scaler.mean_[0], train_vals.mean(), rtol=1e-6)


def test_pipeline_windows_within_split_boundaries(write_tsf):
    path = write_tsf({"T1": _series(0)})
    result = run_preprocessing(path, config=_config())
    sp = result.splits["T1"]
    train_ws = result.windows[("T1", "train")]
    val_ws = result.windows[("T1", "val")]
    # No train window extends into the validation period.
    assert train_ws.window_end_ts.max() < val_ws.window_start_ts.min()
    # No val window extends into test.
    test_ws = result.windows[("T1", "test")]
    assert val_ws.window_end_ts.max() < test_ws.window_start_ts.min()


def test_pipeline_save_artifacts(write_tsf, tmp_path):
    path = write_tsf({"T1": _series(0), "T2": _series(50)})
    result = run_preprocessing(path, config=_config())
    out = tmp_path / "artifacts"
    result.save_artifacts(out)
    assert (out / "scaler.joblib").exists()
    assert (out / "preprocess_config.yaml").exists()
    assert (out / "window_metadata.csv").exists()


@pytest.mark.slow
def test_pipeline_real_dataset_subset():
    """Load a small subset of the real dataset (marked slow)."""
    result = run_preprocessing(
        "data/traffic_hourly_dataset.tsf",
        config=None,  # real config: 168/24
        max_series=3,
    )
    assert result.series_length == 17544  # derived from the real data
    assert len(result.splits) == 3
    X, Y, ids, _, _ = result.stack_split("train")
    assert X.shape[1:] == (168, 1)
    assert Y.shape[1] == 24
    assert set(ids) == {"T1", "T2", "T3"}