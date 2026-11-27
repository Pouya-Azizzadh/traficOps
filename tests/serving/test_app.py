"""API tests for the FastAPI app (synthetic bundle, no training)."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from traficops.serving.app import create_app

INPUT_WINDOW = 168


@pytest.fixture
def client(bundle):
    app = create_app(provider=lambda: bundle)
    with TestClient(app) as c:  # triggers lifespan (model load once)
        yield c


def _window(value=0.5):
    return [[value] for _ in range(INPUT_WINDOW)]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_ready(client):
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["status"] == "ready"


def test_model_info(client):
    r = client.get("/model/info")
    body = r.json()
    assert r.status_code == 200
    assert body["input_window"] == INPUT_WINDOW and body["horizon"] == 24


def test_predict_valid(client):
    r = client.post("/predict", json={"series_id": "T1", "input_window": _window()})
    assert r.status_code == 200
    body = r.json()
    assert body["series_id"] == "T1"
    assert len(body["forecast"]) == 24
    assert all(np.isfinite(body["forecast"]))


def test_predict_wrong_shape_422(client):
    r = client.post("/predict", json={"series_id": "T1", "input_window": _window()[:-1]})
    assert r.status_code == 422


def test_predict_nan_422(client):
    import json

    bad = _window()
    bad[0][0] = float("nan")
    r = client.post(
        "/predict",
        content=json.dumps({"series_id": "T1", "input_window": bad}),
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 422


def test_predict_bad_timestamps_422(client):
    ts = ["2015-01-01T00:00:00"] * INPUT_WINDOW
    ts[1] = "2015-01-01T05:00:00"  # gap -> not hourly
    r = client.post(
        "/predict",
        json={"series_id": "T1", "input_window": _window(), "timestamps": ts},
    )
    assert r.status_code == 422


def test_predict_good_timestamps_ok(client):
    from datetime import datetime, timedelta

    base = datetime(2015, 1, 1)
    ts = [(base + timedelta(hours=i)).isoformat() for i in range(INPUT_WINDOW)]
    r = client.post(
        "/predict",
        json={"series_id": "T1", "input_window": _window(), "timestamps": ts},
    )
    assert r.status_code == 200


def test_metrics_endpoint(client):
    client.get("/health")
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "traficops_requests_total" in r.text


def test_import_does_not_load_model():
    # Importing the module must not load a model (no startup triggered).
    import traficops.serving.app as app_module

    assert getattr(app_module.app.state, "bundle", None) is None