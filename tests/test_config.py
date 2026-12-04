"""Unit tests for ClientConfig and environment variable loading."""

import pytest

from month2_cli_agent.config import ClientConfig


def test_from_env_missing_api_key_raises_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing ANTHROPIC_API_KEY raises ValueError mentioning the variable name."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        ClientConfig.from_env()


def test_from_env_strips_api_key_parses_retries_and_hides_key_in_repr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strips whitespace from API key, parses retries, and hides key in repr."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "  sk-test-123  ")
    monkeypatch.setenv("ANTHROPIC_MAX_RETRIES", "5")

    config = ClientConfig.from_env()

    assert config.api_key == "sk-test-123"
    assert config.max_retries == 5
    assert "sk-test-123" not in repr(config)