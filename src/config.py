from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DOCS_ASSETS_DIR = ROOT_DIR / "docs" / "assets"
SQL_DIR = ROOT_DIR / "sql"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    postgres_user: str = "fraud_user"
    postgres_password: str = ""
    postgres_db: str = "fpd_risk_db"
    postgres_host: str = "postgres"
    postgres_port: int = 5432

    mlflow_tracking_uri: str = "http://mlflow:5000"
    mlflow_experiment_name: str = "fpd-synthetic-identity-detection"

    fn_cost_idr: float = 12_750_000.0
    fp_cost_idr: float = 1_800_000.0
    loss_given_default: float = 0.85

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
