"""Configuration loader for the Anthropic Messages API client."""

import os
from dataclasses import dataclass, field

DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
DEFAULT_API_VERSION = "2026-10-21"
DEFAULT_MODEL = "claude-haiku-4-5"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RETRIES = 3


@dataclass(frozen=True)
class ClientConfig:
    """Immutable configuration settings for the Claude async client."""

    api_key: str = field(repr=False)
    base_url: str = DEFAULT_BASE_URL
    api_version: str = DEFAULT_API_VERSION
    default_model: str = DEFAULT_MODEL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES

    @classmethod
    def from_env(cls) -> "ClientConfig":
        """Load configuration from environment variables."""
        # Strip whitespace to catch blank or accidental newline keys.
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is missing from environment.")
        return cls(
            api_key=api_key,
            base_url=os.getenv("ANTHROPIC_BASE_URL", DEFAULT_BASE_URL).strip(),
            api_version=os.getenv("ANTHROPIC_API_VERSION", DEFAULT_API_VERSION).strip(),
            default_model=os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL).strip(),
        )
