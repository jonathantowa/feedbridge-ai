"""FeedBridge AI 프로젝트의 환경변수와 공통 경로 설정."""

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """`.env` 파일 또는 시스템 환경변수에서 프로젝트 설정을 읽는다."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    data_processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    data_snapshots_dir: Path = PROJECT_ROOT / "data" / "snapshots"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3.5:2b"

    oracle_user: str | None = None
    oracle_password: str | None = None
    oracle_dsn: str | None = None

    @field_validator(
        "data_raw_dir",
        "data_processed_dir",
        "data_snapshots_dir",
        "artifacts_dir",
        mode="after",
    )
    @classmethod
    def resolve_project_relative_path(cls, value: Path) -> Path:
        """환경변수의 상대 경로를 프로젝트 루트 기준으로 해석한다."""
        return value if value.is_absolute() else PROJECT_ROOT / value

    @property
    def model_artifacts_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def metrics_artifacts_dir(self) -> Path:
        return self.artifacts_dir / "metrics"

    @property
    def prediction_artifacts_dir(self) -> Path:
        return self.artifacts_dir / "predictions"

    @property
    def report_artifacts_dir(self) -> Path:
        return self.artifacts_dir / "reports"


@lru_cache
def get_settings() -> Settings:
    """프로세스 안에서 같은 설정 객체를 재사용한다."""
    return Settings()
