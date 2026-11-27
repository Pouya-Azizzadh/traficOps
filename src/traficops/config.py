"""Environment-based configuration using pydantic-settings.

No hardcoded credentials. Values come from environment variables / .env.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # MLflow
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_backend_store_uri: str = ""
    mlflow_artifact_root: str = "/var/mlflow/artifacts"

    # PostgreSQL
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "traficops"
    postgres_user: str = "traficops"
    postgres_password: str = ""

    # Serving
    model_name: str = "traffic-lstm"
    model_stage: str = "Production"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Reproducibility
    random_seed: int = 42

    @property
    def database_url(self) -> str:
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


def get_settings() -> Settings:
    """Return a cached Settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


_settings: Settings | None = None