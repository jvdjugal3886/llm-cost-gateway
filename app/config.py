from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_prefix="GATEWAY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    provider_mode: Literal["dry_run", "live"] = "dry_run"
    api_base_url: str = "https://openrouter.ai/api/v1"
    api_key: str = ""

    model_cheap: str = "google/gemini-2.5-flash-lite"
    model_mid: str = "google/gemini-2.5-flash"
    model_frontier: str = "anthropic/claude-sonnet-4.5"

    max_retries: int = 2
    retry_base_seconds: float = 0.25
    timeout_seconds: float = 30.0

    db_path: str = "data/telemetry.db"

    # Semantic caching (Milestone 2)
    cache_enabled: bool = True
    cache_similarity_threshold: float = 0.85
    cache_ttl_seconds: int = 3600
    cache_max_entries: int = 1000
    cache_max_temperature: float = 0.7
    embedding_mode: Literal["local", "live"] = "local"
    embedding_model: str = "openai/text-embedding-3-small"

    # Prompt prefix caching layout (Milestone 2)
    prompt_cache_enabled: bool = True
    prompt_cache_min_tokens: int = 32
    prompt_cache_ttl_seconds: int = 300
    prompt_cache_input_discount: float = 0.75

    # Async batch queue & DLQ (Milestone 4)
    batch_max_concurrency: int = 4
    batch_max_items: int = 500

    def model_for_tier(self, tier: Literal["cheap", "mid", "frontier"]) -> str:
        mapping = {
            "cheap": self.model_cheap,
            "mid": self.model_mid,
            "frontier": self.model_frontier,
        }
        return mapping[tier]


@lru_cache
def get_settings() -> Settings:
    return Settings()
