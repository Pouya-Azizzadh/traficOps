"""Tests for tracking configuration (env-based, no hardcoded secrets)."""

from traficops.config import Settings
from traficops.tracking.mlflow_client import resolve_backend_uri


def test_default_backend_is_sqlite_when_unset():
    s = Settings(mlflow_backend_store_uri="")
    assert resolve_backend_uri(s) == "sqlite:///mlflow.db"


def test_backend_uri_from_env(monkeypatch):
    s = Settings(mlflow_backend_store_uri="postgresql+psycopg://u:p@h:5432/db")
    assert resolve_backend_uri(s).startswith("postgresql+psycopg://")


def test_no_hardcoded_password():
    # Default password must be empty (no secret baked into code).
    assert Settings().postgres_password == ""


def test_database_url_uses_env(monkeypatch):
    s = Settings(postgres_user="u", postgres_password="secret", postgres_db="d")
    assert "secret" in s.database_url
    assert s.database_url.startswith("postgresql+psycopg://u:secret@")


def test_settings_read_from_environment(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://example:5000")
    monkeypatch.setenv("POSTGRES_PASSWORD", "envsecret")
    s = Settings()
    assert s.mlflow_tracking_uri == "http://example:5000"
    assert s.postgres_password == "envsecret"