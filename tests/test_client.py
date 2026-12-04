"""Tests for ClaudeClient retries, errors and response parsing."""

import httpx
import pytest

from month2_cli_agent.client import ClaudeClient
from month2_cli_agent.config import ClientConfig
from month2_cli_agent.exceptions import ClaudeSpendCapError
from month2_cli_agent.models import MessageItem, MessagesRequest, MessagesResponse


class SequenceHandler:
    """Mock transport handler: returns queued items in order."""

    def __init__(self, items: list[httpx.Response | Exception]) -> None:
        self.items = items
        self.calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.calls >= len(self.items):
            raise AssertionError("Unexpected extra request")
        item = self.items[self.calls]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return item


def make_client(handler: SequenceHandler, max_retries: int = 2) -> ClaudeClient:
    """Build a client wired to the mock transport."""
    config = ClientConfig(api_key="test-key", max_retries=max_retries)
    return ClaudeClient(config, transport=httpx.MockTransport(handler))


def make_request() -> MessagesRequest:
    """Build a minimal valid request."""
    return MessagesRequest(
        model="test-model",
        max_tokens=16,
        messages=[MessageItem(role="user", content="Hi")],
    )


def success_response() -> httpx.Response:
    """Build a minimal valid 200 response."""
    return httpx.Response(
        200,
        json={
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "test-model",
            "content": [{"type": "text", "text": "Hello"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 2},
        },
    )


def error_response(
    status: int,
    error_code: str | None = None,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    """Build an Anthropic-style error response."""
    error: dict[str, object] = {"type": "api_error", "message": "boom"}
    if error_code is not None:
        error["details"] = {"error_code": error_code}
    body = {"type": "error", "error": error, "request_id": "req_test"}
    return httpx.Response(status, json=body, headers=headers)


async def test_create_message_success() -> None:
    """A 200 response is validated and returned."""
    handler = SequenceHandler([success_response()])
    async with make_client(handler) as client:
        response = await client.create_message(make_request())

    assert isinstance(response, MessagesResponse)
    assert response.text == "Hello"
    assert handler.calls == 1

async def test_spend_cap_is_not_retried() -> None:
    """A spend-cap 429 raises immediately, without a second request."""
    capped = error_response(429, error_code="enforced_spend_limit_reached")
    handler = SequenceHandler([capped])
    async with make_client(handler) as client:
        with pytest.raises(ClaudeSpendCapError):
            await client.create_message(make_request())

    assert handler.calls == 1