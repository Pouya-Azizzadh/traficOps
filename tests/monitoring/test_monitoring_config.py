"""Phase 9 tests: Prometheus config, metric exposure, Grafana provisioning."""

import json
from pathlib import Path

import numpy as np
import yaml
from fastapi.testclient import TestClient

MON = Path(__file__).resolve().parents[2] / "monitoring"
APP_SRC = Path(__file__).resolve().parents[2] / "src" / "traficops" / "serving" / "app.py"


def test_prometheus_config_valid_and_scrape_targets():
    cfg = yaml.safe_load((MON / "prometheus" / "prometheus.yml").read_text())
    jobs = {j["job_name"]: j for j in cfg["scrape_configs"]}
    assert "traficops-api" in jobs
    api = jobs["traficops-api"]
    assert api["metrics_path"] == "/metrics"
    targets = api["static_configs"][0]["targets"]
    assert any("8000" in t for t in targets)
    assert "node" in jobs  # infrastructure health


def test_grafana_datasource_provisioning():
    ds = yaml.safe_load(
        (MON / "grafana" / "provisioning" / "datasources" / "datasource.yml").read_text()
    )
    entry = ds["datasources"][0]
    assert entry["type"] == "prometheus"
    assert entry["url"].startswith("http://")


def test_grafana_dashboard_provider():
    prov = yaml.safe_load(
        (MON / "grafana" / "provisioning" / "dashboards" / "dashboards.yml").read_text()
    )
    assert prov["providers"][0]["type"] == "file"


def test_dashboard_json_valid_and_references_existing_metrics():
    dash = json.loads((MON / "grafana" / "dashboards" / "traficops-overview.json").read_text())
    raw = (MON / "grafana" / "dashboards" / "traficops-overview.json").read_text()
    exprs = json.dumps(dash)
    # Reuses existing metric names (no duplicates introduced).
    assert "traficops_requests_total" in exprs
    assert "traficops_request_latency_seconds_bucket" in exprs
    assert "traficops_predictions_total" in exprs
    # Required signals: percentiles, error rate, availability.
    assert "histogram_quantile" in exprs
    assert "status=~" in raw and "5.." in raw
    assert "up{job=" in raw and "traficops-api" in raw


def test_no_duplicate_metric_definitions():
    src = APP_SRC.read_text()
    assert src.count('"traficops_requests_total"') == 1
    assert src.count('"traficops_request_latency_seconds"') == 1
    assert src.count('"traficops_predictions_total"') == 1


def test_metrics_endpoint_exposes_instrumentation():
    from traficops.data.preprocess import fit_scaler
    from traficops.models.configs import LSTMConfig
    from traficops.models.lstm import LSTMForecaster
    from traficops.serving.app import create_app
    from traficops.serving.model_loader import ModelBundle

    cfg = LSTMConfig(input_size=1, hidden_size=8, num_layers=1, dropout=0.0, forecast_horizon=24)
    bundle = ModelBundle(
        model=LSTMForecaster(cfg),
        scaler=fit_scaler([np.random.RandomState(0).randn(100)]),
        input_window=168,
        horizon=24,
        name="t",
        version="test",
        source="artifact",
    )
    app = create_app(provider=lambda: bundle)
    with TestClient(app) as client:
        client.get("/health")
        client.post("/predict", json={"series_id": "T1", "input_window": [[0.5] for _ in range(168)]})
        body = client.get("/metrics").text
    assert "traficops_requests_total" in body
    assert "traficops_request_latency_seconds" in body
    assert "traficops_predictions_total" in body