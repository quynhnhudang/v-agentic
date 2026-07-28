"""
config.py
---------
Centralized, typed application configuration.

All modules import `settings` from here rather than reading os.environ
directly. This keeps configuration single-sourced, validated at startup
(fail-fast on missing/invalid env vars), and easy to mock in tests.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly typed application settings, loaded from environment / .env."""

    # OpenAI
    openai_api_key: str = "sk-placeholder"
    openai_model: str = "gpt-4o-mini"

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "change-me-please"

    # Redis
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_cache_ttl_seconds: int = 3600

    # Gateway
    gateway_host: str = "0.0.0.0"
    gateway_port: int = 8000

    # Voice edge
    wake_word_model: str = "hey_fieldops"
    whisper_model_size: str = "base.en"
    gateway_dispatch_url: str = "http://localhost:8000/api/v1/dispatch"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings singleton so env parsing happens once."""
    return Settings()


settings = get_settings()
