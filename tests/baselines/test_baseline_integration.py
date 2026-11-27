"""Integration: Seasonal Naive evaluated on the same test split as the LSTM.

Reuses the Phase 2 preprocessing pipeline and the shared evaluation pipeline
(``evaluate`` + ``loaders_from_result``) with MAE and MSE.
"""

import numpy as np

from traficops.baselines.seasonal_naive import SeasonalNaiveBaseline, SeasonalNaiveConfig
from traficops.data.pipeline import run_preprocessing
from traficops.training.dataloader import loaders_from_result
from traficops.training.evaluator import evaluate


def _config():
    return {
        "windowing": {"input_window": 4, "forecast_horizon": 2, "stride": 1},
        "split": {"train": 0.70, "val": 0.15, "test": 0.15},
        "scaling": {"method": "standard"},
    }


def _series(offset):
    # Weekly-like pattern with period 4 so seasonal naive is meaningful.
    return [offset + (i % 4) for i in range(40)]


def test_baseline_evaluated_on_test_split(write_tsf):
    path = write_tsf({"T1": _series(0), "T2": _series(100)})
    result = run_preprocessing(path, config=_config())

    _, _, test_loader = loaders_from_result(result, batch_size=4, seed=42)

    baseline = SeasonalNaiveBaseline(
        SeasonalNaiveConfig(input_window=4, period=4, forecast_horizon=2)
    )
    metrics = evaluate(baseline, test_loader)

    assert set(metrics) == {"mse", "mae", "n_samples"}
    assert metrics["n_samples"] > 0
    assert np.isfinite(metrics["mse"]) and np.isfinite(metrics["mae"])
    assert metrics["mse"] >= 0 and metrics["mae"] >= 0


def test_baseline_matches_manual_first_values(write_tsf):
    path = write_tsf({"T1": _series(0)})
    result = run_preprocessing(path, config=_config())
    xt, yt, *_ = result.stack_split("test")

    baseline = SeasonalNaiveBaseline(
        SeasonalNaiveConfig(input_window=4, period=4, forecast_horizon=2)
    )
    import torch

    with torch.no_grad():
        preds = baseline(torch.as_tensor(xt)).numpy()

    # For input_window == period, forecast equals the first `horizon` inputs.
    np.testing.assert_allclose(preds[:, 0], xt[:, 0, 0])
    np.testing.assert_allclose(preds[:, 1], xt[:, 1, 0])