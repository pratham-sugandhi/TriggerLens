"""Environment-backed settings.

Phase 1 reads local runtime options only. No model provider is configured.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Local settings loaded from the environment and an optional `.env` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "local"
    log_level: str = "INFO"
    # Intentionally empty until a provider is chosen in a later phase.
    llm_provider: str | None = None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings for this process."""
    return Settings()
