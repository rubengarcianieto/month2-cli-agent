"""Unit tests for retry, backoff, and retryability helpers."""

import httpx
import pytest

from month2_cli_agent.client import (
    calculate_backoff,
    is_retryable,
    parse_retry_after,
)
from month2_cli_agent.exceptions import ClaudeAPIError, ClaudeSpendCapError


def make_response(
    status_code: int,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    """Build a minimal httpx.Response for helper unit tests."""
    return httpx.Response(status_code=status_code, headers=headers or {})


@pytest.mark.parametrize(
    ("header_value", "expected"),
    [
        ("7", 7.0),
        ("abc", None),
        ("0", None),
        ("-3", None),
        (None, None),
    ],
)
def test_parse_retry_after(header_value: str | None, expected: float | None) -> None:
    """Verify parsing of positive numeric Retry-After headers and fallback to None."""
    headers = {"retry-after": header_value} if header_value is not None else {}
    response = make_response(status_code=429, headers=headers)

    assert parse_retry_after(response) == expected


@pytest.mark.parametrize(
    ("attempt", "retry_after", "expected"),
    [
        (0, None, 0.5),
        (1, None, 1.0),
        (10, None, 8.0),
        (0, 7.0, 7.0),
        (3, 600.0, 600.0),
    ],
)
def test_calculate_backoff(
    monkeypatch: pytest.MonkeyPatch,
    attempt: int,
    retry_after: float | None,
    expected: float,
) -> None:
    """Verify backoff honors retry_after and bounded exponential progression."""
    monkeypatch.setattr("month2_cli_agent.client.random.uniform", lambda _a, _b: 0.0)

    assert calculate_backoff(attempt, retry_after) == expected


@pytest.mark.parametrize(
    ("status_code", "headers", "expected"),
    [
        (500, {}, True),
        (529, {}, True),
        (429, {}, True),
        (404, {}, False),
        (400, {}, False),
        (503, {"x-should-retry": "false"}, False),
        (400, {"x-should-retry": "true"}, True),
    ],
)
def test_is_retryable(
    status_code: int,
    headers: dict[str, str],
    expected: bool,
) -> None:
    """Verify retryability rules across status codes and x-should-retry header."""
    response = make_response(status_code=status_code, headers=headers)
    error = ClaudeAPIError(
        message=f"Error {status_code}",
        status_code=status_code,
    )

    assert is_retryable(response, error) is expected


def test_is_retryable_spend_cap_ignores_should_retry_header() -> None:
    """A ClaudeSpendCapError is never retryable even with x-should-retry: true."""
    response = make_response(status_code=429, headers={"x-should-retry": "true"})
    spend_cap_error = ClaudeSpendCapError(
        message="Monthly spend cap reached",
        error_code="enforced_spend_limit_reached",
    )

    assert is_retryable(response, spend_cap_error) is False
