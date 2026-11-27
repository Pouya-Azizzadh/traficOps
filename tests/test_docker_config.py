"""Phase 10 tests: Docker Compose, Dockerfiles, env, CI, dockerignore."""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "docker-compose.yml"
EXPECTED_SERVICES = {
    "db",
    "mlflow",
    "api",
    "airflow-init",
    "airflow-webserver",
    "airflow-scheduler",
    "prometheus",
    "grafana",
    "node-exporter",
}


def _compose():
    return yaml.safe_load(COMPOSE.read_text())


def test_compose_has_all_services():
    assert set(_compose()["services"]) == EXPECTED_SERVICES


def test_compose_healthchecks_and_restart():
    services = _compose()["services"]
    for name in ("db", "api", "mlflow", "prometheus", "grafana", "airflow-webserver"):
        assert "healthcheck" in services[name], name
    for spec in services.values():
        assert spec.get("restart"), "every service needs a restart policy"


def test_compose_volumes_and_networks():
    c = _compose()
    assert set(c["volumes"]) >= {"pgdata", "mlflow_artifacts", "prometheus_data", "grafana_data"}
    assert "traficops" in c["networks"]


def test_api_depends_on_db_and_mlflow():
    api = _compose()["services"]["api"]
    assert "db" in api["depends_on"]
    assert "mlflow" in api["depends_on"]


def test_airflow_init_runs_before_webserver_and_scheduler():
    services = _compose()["services"]
    for svc in ("airflow-webserver", "airflow-scheduler"):
        dep = services[svc]["depends_on"]["airflow-init"]
        assert dep["condition"] == "service_completed_successfully"


def test_no_hardcoded_secrets_uses_env():
    text = COMPOSE.read_text()
    assert "${POSTGRES_PASSWORD" in text
    assert "${GF_SECURITY_ADMIN_PASSWORD" in text
    # No literal password assignment outside interpolation defaults.
    assert "POSTGRES_PASSWORD: change-me\n" not in text


def test_mlflow_uses_postgres_backend():
    mlflow = _compose()["services"]["mlflow"]
    env = mlflow["environment"]
    assert env["MLFLOW_BACKEND_STORE_URI"].startswith("postgresql+psycopg://")
    assert "traficops_mlflow" in env["MLFLOW_BACKEND_STORE_URI"]


def test_dockerfiles_and_dockerignore_exist():
    for df in ("Dockerfile.api", "Dockerfile.mlflow", "Dockerfile.airflow"):
        assert (ROOT / "docker" / df).exists(), df
    assert (ROOT / ".dockerignore").exists()


def test_env_example_has_compose_keys():
    env = (ROOT / ".env.example").read_text()
    for key in (
        "POSTGRES_PASSWORD",
        "AIRFLOW_FERNET_KEY",
        "GF_SECURITY_ADMIN_PASSWORD",
        "MLFLOW_BACKEND_STORE_URI",
        "TRAFFICOPS_ALLOW_NO_MODEL",
    ):
        assert key in env


def test_ci_workflow_valid():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    steps = wf["jobs"]["test"]["steps"]
    joined = json.dumps(steps)
    assert "pytest" in joined
    assert "ruff" in joined


def test_prometheus_scrape_config_present():
    cfg = yaml.safe_load((ROOT / "monitoring" / "prometheus" / "prometheus.yml").read_text())
    jobs = {j["job_name"] for j in cfg["scrape_configs"]}
    assert {"traficops-api", "node"} <= jobs