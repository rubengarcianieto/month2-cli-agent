"""Async HTTP client for the Anthropic Messages API with retries and backoff."""

import asyncio
import random
from types import TracebackType
from typing import Any, Self

import httpx

from month2_cli_agent.config import ClientConfig
from month2_cli_agent.exceptions import (
    ClaudeAPIError,
    ClaudeClientError,
    ClaudeRateLimitError,
    ClaudeSpendCapError,
)
from month2_cli_agent.models import MessagesRequest, MessagesResponse
from month2_cli_agent.trace import CallTrace, build_call_trace

MESSAGES_ENDPOINT = "/v1/messages"
RETRYABLE_STATUS_CODES = {408, 409, 429}
MAX_RETRY_AFTER_SECONDS = 120.0
HTTP_SERVER_ERROR_MIN = 500
HTTP_SERVER_ERROR_MAX = 599
HTTP_RATE_LIMIT_STATUS = 429
SPEND_CAP_ERROR_CODES = {"enforced_spend_limit_reached", "spend_cap_exceeded"}
BASE_BACKOFF_SECONDS = 0.5
MAX_BACKOFF_SECONDS = 8.0
JITTER_MIN_SECONDS = 0.0
JITTER_MAX_SECONDS = 0.25


def parse_retry_after(response: httpx.Response) -> float | None:
    """Parse positive Retry-After seconds, or return None if invalid/missing."""
    raw_value = response.headers.get("retry-after")
    if raw_value is None:
        return None
    try:
        parsed = float(raw_value.strip())
    except ValueError:
        return None
    if parsed <= 0:
        return None
    return parsed


def calculate_backoff(attempt: int, retry_after: float | None) -> float:
    """Return full retry_after when set, or bounded exponential backoff."""
    if retry_after is not None:
        return retry_after
    base_delay = min(BASE_BACKOFF_SECONDS * (2**attempt), MAX_BACKOFF_SECONDS)
    jitter = random.uniform(JITTER_MIN_SECONDS, JITTER_MAX_SECONDS)
    return base_delay + jitter


def is_retryable(response: httpx.Response, error: ClaudeAPIError) -> bool:
    """Evaluate retryability: spend cap -> x-should-retry -> retryable status/5xx."""
    if isinstance(error, ClaudeSpendCapError):
        return False

    should_retry = response.headers.get("x-should-retry")
    if should_retry is not None:
        normalized = should_retry.strip().lower()
        if normalized == "true":
            return True
        if normalized == "false":
            return False

    if HTTP_SERVER_ERROR_MIN <= response.status_code <= HTTP_SERVER_ERROR_MAX:
        return True
    return response.status_code in RETRYABLE_STATUS_CODES


class ClaudeClient:
    """Hand-built async client for Anthropic /v1/messages."""

    def __init__(
        self,
        config: ClientConfig,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Initialize the underlying httpx.AsyncClient with auth headers."""
        self.config = config
        self._client = httpx.AsyncClient(
            base_url=config.base_url,
            timeout=httpx.Timeout(config.timeout_seconds),
            headers=self._build_headers(),
            transport=transport,
        )

    async def __aenter__(self) -> Self:
        """Enter async context manager and return self."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Close the underlying HTTP client when exiting context."""
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying httpx.AsyncClient."""
        await self._client.aclose()

    def _build_headers(self) -> dict[str, str]:
        """Build default Anthropic API headers from configuration."""
        return {
            "x-api-key": self.config.api_key,
            "anthropic-version": self.config.api_version,
            "content-type": "application/json",
        }

    def _extract_error_code(self, error_obj: dict[str, Any]) -> str | None:
        """Extract error code from top-level code or nested details.error_code."""
        details = error_obj.get("details")
        if isinstance(details, dict):
            nested_code = details.get("error_code")
            if isinstance(nested_code, str) and nested_code:
                return nested_code
        top_code = error_obj.get("code")
        if isinstance(top_code, str) and top_code:
            return top_code
        return None

    def _build_api_error(self, response: httpx.Response) -> ClaudeAPIError:
        """Parse an HTTP error response into a typed ClaudeAPIError subclass."""
        request_id = response.headers.get("request-id") or response.headers.get(
            "x-request-id"
        )
        message = f"HTTP {response.status_code} error from Claude API"
        error_type: str | None = None
        error_code: str | None = None

        try:
            payload = response.json()
        except ValueError:
            payload = None

        if isinstance(payload, dict):
            error_obj = payload.get("error")
            if isinstance(error_obj, dict):
                raw_msg = error_obj.get("message")
                if isinstance(raw_msg, str) and raw_msg.strip():
                    message = raw_msg.strip()
                raw_type = error_obj.get("type")
                if isinstance(raw_type, str) and raw_type.strip():
                    error_type = raw_type.strip()
                error_code = self._extract_error_code(error_obj)

        if response.status_code == HTTP_RATE_LIMIT_STATUS:
            retry_after = parse_retry_after(response)
            if error_code in SPEND_CAP_ERROR_CODES:
                return ClaudeSpendCapError(
                    message=message,
                    retry_after=retry_after,
                    error_code=error_code,
                    request_id=request_id,
                )
            return ClaudeRateLimitError(
                message=message,
                retry_after=retry_after,
                error_code=error_code,
                request_id=request_id,
            )

        return ClaudeAPIError(
            message=message,
            status_code=response.status_code,
            error_type=error_type,
            error_code=error_code,
            request_id=request_id,
        )

    async def create_message_with_trace(
        self,
        request: MessagesRequest,
    ) -> tuple[MessagesResponse, CallTrace]:
        """Send a /v1/messages request with retries and return response plus trace."""
        payload = request.model_dump(exclude_none=True)
        if not payload.get("model"):
            payload["model"] = self.config.default_model

        for attempt in range(self.config.max_retries + 1):
            try:
                response = await self._client.post(MESSAGES_ENDPOINT, json=payload)
            except httpx.TransportError as exc:
                if attempt >= self.config.max_retries:
                    raise ClaudeClientError(
                        f"Transport error calling Claude API: {exc}"
                    ) from exc
                delay = calculate_backoff(attempt, retry_after=None)
                await asyncio.sleep(delay)
                continue

            if response.is_success:
                request_id = response.headers.get("request-id") or response.headers.get(
                    "x-request-id"
                )
                try:
                    data = response.json()
                    parsed_response = MessagesResponse.model_validate(data)
                except Exception as exc:
                    raise ClaudeClientError(f"Invalid response payload: {exc}") from exc
                trace = build_call_trace(
                    request=request,
                    response=parsed_response,
                    api_version=self.config.api_version,
                    request_id=request_id,
                )
                return parsed_response, trace

            api_error = self._build_api_error(response)
            should_retry = is_retryable(response, api_error)
            if not should_retry or attempt >= self.config.max_retries:
                raise api_error

            retry_after = parse_retry_after(response)
            if retry_after is not None and retry_after > MAX_RETRY_AFTER_SECONDS:
                raise api_error
            delay = calculate_backoff(attempt, retry_after=retry_after)
            await asyncio.sleep(delay)

        raise ClaudeClientError("Unexpected retry loop termination.")

    async def create_message(self, request: MessagesRequest) -> MessagesResponse:
        """Send a /v1/messages request and return a validated MessagesResponse."""
        response, _trace = await self.create_message_with_trace(request)
        return response
