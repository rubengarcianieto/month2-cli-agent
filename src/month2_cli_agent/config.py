"""Client configuration and environment variable loading."""

import os
from dataclasses import dataclass

DEFAULT_BASE_URL = "https://api.anthropic.com"
DEFAULT_API_VERSION = "2026-10-21"
DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_RETRIES = 3


def _read_env(name: str, default: str) -> str:
    """Return an environment variable stripped of spaces, or the default."""
    return os.getenv(name, default).strip()


@dataclass(repr=False)
class ClientConfig:
    """Configuration values for ClaudeClient."""

    api_key: str
    base_url: str = DEFAULT_BASE_URL
    api_version: str = DEFAULT_API_VERSION
    default_model: str = DEFAULT_MODEL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES  # Extra attempts after the first.

    def __repr__(self) -> str:
        """Render a safe representation without exposing api_key."""
        return (
            f"ClientConfig(base_url={self.base_url!r}, "
            f"api_version={self.api_version!r}, "
            f"default_model={self.default_model!r}, "
            f"timeout_seconds={self.timeout_seconds!r}, "
            f"max_retries={self.max_retries!r})"
        )

    @classmethod
    def from_env(cls) -> "ClientConfig":
        """Load configuration from environment variables."""
        api_key = _read_env("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is missing from environment.")

        timeout = float(
            _read_env("ANTHROPIC_TIMEOUT", str(DEFAULT_TIMEOUT_SECONDS))
        )
        retries = int(
            _read_env("ANTHROPIC_MAX_RETRIES", str(DEFAULT_MAX_RETRIES))
        )

        return cls(
            api_key=api_key,
            base_url=_read_env("ANTHROPIC_BASE_URL", DEFAULT_BASE_URL),
            api_version=_read_env("ANTHROPIC_API_VERSION", DEFAULT_API_VERSION),
            default_model=_read_env("ANTHROPIC_MODEL", DEFAULT_MODEL),
            timeout_seconds=timeout,
            max_retries=retries,
        )
