"""Unit tests for ClaudeClient using httpx.MockTransport."""

import httpx
import pytest

from month2_cli_agent.client import ClaudeClient
from month2_cli_agent.config import ClientConfig
from month2_cli_agent.exceptions import ClaudeAPIError, ClaudeSpendCapError
from month2_cli_agent.models import MessageItem, MessagesRequest


def make_config(max_retries: int = 2) -> ClientConfig:
    """Create a deterministic client configuration for tests."""
    return ClientConfig(
        api_key="test-key",
        default_model="claude-haiku-4-5",
        api_version="2026-10-21",
        timeout_seconds=5.0,
        max_retries=max_retries,
    )


def make_request() -> MessagesRequest:
    """Build a minimal valid MessagesRequest for tests."""
    return MessagesRequest(
        model="claude-haiku-4-5",
        max_tokens=64,
        messages=[MessageItem(role="user", content="Hello")],
    )


def error_response(status_code: int, error_code: str | None = None) -> httpx.Response:
    """Build a mock HTTP error response with optional error.details.error_code."""
    error_body: dict[str, object] = {
        "type": "rate_limit_error" if status_code == 429 else "invalid_request_error",
        "message": "Simulated error response",
    }
    if error_code is not None:
        error_body["details"] = {"error_code": error_code}

    return httpx.Response(
        status_code=status_code,
        json={"error": error_body},
    )


class SequenceHandler:
    """Mock transport handler returning preconfigured responses in order."""

    def __init__(self, responses: list[httpx.Response]) -> None:
        """Store responses to return sequentially and initialize call counter."""
        self._responses = list(responses)
        self.calls = 0

    def __call__(self, _request: httpx.Request) -> httpx.Response:
        """Return the next configured response and increment call count."""
        self.calls += 1
        if not self._responses:
            raise AssertionError("No more mock responses configured.")
        return self._responses.pop(0)


def make_client(handler: SequenceHandler, max_retries: int = 2) -> ClaudeClient:
    """Instantiate ClaudeClient wired to a MockTransport."""
    transport = httpx.MockTransport(handler)
    return ClaudeClient(make_config(max_retries=max_retries), transport=transport)


async def test_spend_cap_is_not_retried() -> None:
    """A spend-cap 429 raises immediately, without a second request."""
    capped = error_response(429, error_code="enforced_spend_limit_reached")
    handler = SequenceHandler([capped])
    async with make_client(handler) as client:
        with pytest.raises(ClaudeSpendCapError):
            await client.create_message(make_request())

    assert handler.calls == 1


async def test_400_is_not_retried() -> None:
    """A 400 client error raises ClaudeAPIError immediately without retrying."""
    bad_request = error_response(400)
    handler = SequenceHandler([bad_request])
    async with make_client(handler) as client:
        with pytest.raises(ClaudeAPIError) as exc_info:
            await client.create_message(make_request())

    assert exc_info.value.status_code == 400
    assert handler.calls == 1