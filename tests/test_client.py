"""Unit tests for ClaudeClient using httpx.MockTransport."""

import httpx
import pytest

from month2_cli_agent.client import ClaudeClient
from month2_cli_agent.config import ClientConfig
from month2_cli_agent.exceptions import (
    ClaudeAPIError,
    ClaudeClientError,
    ClaudeRateLimitError,
    ClaudeSpendCapError,
)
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


def success_response(text: str = "Hello") -> httpx.Response:
    """Build a valid 200 JSON response for /v1/messages."""
    return httpx.Response(
        status_code=200,
        json={
            "id": "msg_test_001",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        },
    )


class SequenceHandler:
    """Mock transport handler returning responses or raising exceptions in order."""

    def __init__(self, items: list[httpx.Response | BaseException]) -> None:
        """Store responses/exceptions sequentially and initialize call counter."""
        self._items = list(items)
        self.calls = 0

    def __call__(self, _request: httpx.Request) -> httpx.Response:
        """Return the next configured response or raise the next exception."""
        self.calls += 1
        if not self._items:
            raise AssertionError("No more mock items configured.")
        item = self._items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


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


async def test_429_waits_retry_after_then_succeeds(sleeps: list[float]) -> None:
    """A 429 with retry-after sleeps that exact duration and succeeds on retry."""
    rate_limited = httpx.Response(
        status_code=429,
        headers={"retry-after": "7"},
        json={"error": {"type": "rate_limit_error", "message": "Rate limited"}},
    )
    handler = SequenceHandler([rate_limited, success_response("Hello")])
    async with make_client(handler, max_retries=2) as client:
        response = await client.create_message(make_request())

    assert response.text == "Hello"
    assert handler.calls == 2
    assert sleeps == [7.0]


async def test_long_retry_after_goes_back_to_caller(sleeps: list[float]) -> None:
    """Retry-After above limit raises immediately without sleeping."""
    long_retry = httpx.Response(
        status_code=429,
        headers={"retry-after": "600"},
        json={"error": {"type": "rate_limit_error", "message": "Long wait"}},
    )
    handler = SequenceHandler([long_retry])
    async with make_client(handler, max_retries=2) as client:
        with pytest.raises(ClaudeRateLimitError) as exc_info:
            await client.create_message(make_request())

    assert exc_info.value.retry_after == 600.0
    assert handler.calls == 1
    assert sleeps == []


async def test_repeated_500_exhausts_retries(sleeps: list[float]) -> None:
    """Repeated 500 responses retry up to max_retries with exponential backoff."""
    handler = SequenceHandler(
        [error_response(500), error_response(500), error_response(500)]
    )
    async with make_client(handler, max_retries=2) as client:
        with pytest.raises(ClaudeAPIError) as exc_info:
            await client.create_message(make_request())

    assert exc_info.value.status_code == 500
    assert handler.calls == 3
    assert sleeps == [0.5, 1.0]


async def test_x_should_retry_false_stops_retries() -> None:
    """A 500 response with x-should-retry: false is not retried."""
    no_retry_500 = httpx.Response(
        status_code=500,
        headers={"x-should-retry": "false"},
        json={"error": {"type": "api_error", "message": "Do not retry"}},
    )
    handler = SequenceHandler([no_retry_500])
    async with make_client(handler, max_retries=2) as client:
        with pytest.raises(ClaudeAPIError) as exc_info:
            await client.create_message(make_request())

    assert exc_info.value.status_code == 500
    assert handler.calls == 1


async def test_timeout_then_success(sleeps: list[float]) -> None:
    """Transport timeout retries once and succeeds on a 200 response."""
    handler = SequenceHandler([httpx.ReadTimeout("Timeout"), success_response("Hello")])
    async with make_client(handler, max_retries=2) as client:
        response = await client.create_message(make_request())

    assert response.text == "Hello"
    assert handler.calls == 2
    assert len(sleeps) == 1


async def test_network_down_raises_client_error() -> None:
    """Exhausting retries on ConnectError raises ClaudeClientError."""
    handler = SequenceHandler(
        [
            httpx.ConnectError("down"),
            httpx.ConnectError("down"),
            httpx.ConnectError("down"),
        ]
    )
    async with make_client(handler, max_retries=2) as client:
        with pytest.raises(ClaudeClientError):
            await client.create_message(make_request())

    assert handler.calls == 3

@pytest.mark.parametrize(
    "raw_response",
    [
        httpx.Response(status_code=200, content=b"not json"),
        httpx.Response(status_code=200, json={"unexpected": "shape"}),
    ],
)
async def test_invalid_success_body_raises_client_error(
    raw_response: httpx.Response,
) -> None:
    """Malformed JSON or unexpected response shape raises ClaudeClientError once."""
    handler = SequenceHandler([raw_response])
    async with make_client(handler, max_retries=2) as client:
        with pytest.raises(ClaudeClientError):
            await client.create_message(make_request())

    assert handler.calls == 1