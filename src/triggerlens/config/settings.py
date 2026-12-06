"""Environment-backed settings.

Loads local runtime options and optional provider settings from the environment
and a local `.env` file.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_HISTORY_BUILDING_MIN_CHECKINS = 1
DEFAULT_HISTORY_ESTABLISHED_MIN_CHECKINS = 7
DEFAULT_HISTORY_WINDOW_DAYS = 30
DEFAULT_HISTORY_RETRIEVAL_LIMIT = 14
DEFAULT_HISTORY_PROMPT_MAX_ITEMS = 5
DEFAULT_FIREBASE_DATABASE_URL = (
    "https://triggerlens-2d0b4-default-rtdb.asia-southeast1.firebasedatabase.app/"
)
StorageBackend = Literal["memory", "firebase"]
HistoryWindowDays = Literal[7, 30, 90]


class Settings(BaseSettings):
    """Local settings loaded from the environment and an optional `.env` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "local"
    log_level: str = "INFO"
    llm_provider: str | None = None
    enable_recommendations: bool = False
    allow_mock_fallback: bool = False
    gemini_api_key: str | None = Field(default=None, repr=False)
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_timeout_seconds: float = Field(default=30.0, gt=0)
    gemini_max_retries: int = Field(default=2, ge=0, le=5)
    gemini_retry_backoff_seconds: float = Field(default=0.5, ge=0.0, le=30.0)
    history_building_min_checkins: int = Field(
        default=DEFAULT_HISTORY_BUILDING_MIN_CHECKINS,
        ge=1,
    )
    history_established_min_checkins: int = Field(
        default=DEFAULT_HISTORY_ESTABLISHED_MIN_CHECKINS,
        ge=2,
    )
    enable_historical_memory: bool = False
    enable_pattern_analysis: bool = False
    history_window_days: HistoryWindowDays = DEFAULT_HISTORY_WINDOW_DAYS
    history_retrieval_limit: int = Field(
        default=DEFAULT_HISTORY_RETRIEVAL_LIMIT,
        ge=1,
        le=90,
    )
    history_prompt_max_items: int = Field(
        default=DEFAULT_HISTORY_PROMPT_MAX_ITEMS,
        ge=1,
        le=20,
    )
    storage_backend: StorageBackend = "memory"
    firebase_database_url: str | None = DEFAULT_FIREBASE_DATABASE_URL
    firebase_credentials_path: str | None = Field(default=None, repr=False)
    firebase_timeout_seconds: float = Field(default=15.0, gt=0)
    firebase_app_name: str = "triggerlens"

    @model_validator(mode="after")
    def validate_history_thresholds(self) -> "Settings":
        if self.history_established_min_checkins <= self.history_building_min_checkins:
            raise ValueError(
                "history_established_min_checkins must be greater than "
                "history_building_min_checkins"
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings for this process."""
    return Settings()
