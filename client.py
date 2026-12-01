"""Async HTTP client for the Anthropic Messages API with retries and backoff."""

import asyncio
import random
from types import TracebackType
from typing import Self

import httpx

from month2_cli_agent.config import ClientConfig
from month2_cli_agent.exceptions import (
    ClaudeAPIError,
    ClaudeClientError,
    ClaudeRateLimitError,
    ClaudeSpendCapError,
)
from month2_cli_agent.models import MessagesRequest, MessagesResponse
from month2_cli_agent.audit import CallTrace, build_call_trace

MESSAGES_ENDPOINT = "/messages"
HTTP_RATE_LIMIT_STATUS = 429
RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504, 529}
SPEND_CAP_ERROR_CODE = "enforced_spend_limit_reached"
BASE_BACKOFF_SECONDS = 1.0
MAX_BACKOFF_SECONDS = 30.0
JITTER_RATIO = 0.25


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
            headers={
                "x-api-key": config.api_key,
                "anthropic-version": config.api_version,
                "content-type": "application/json",
            },
            transport=transport,
        )

    async def __aenter__(self) -> Self:
        """Enter async context manager and return the client."""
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
        """Close the underlying httpx.AsyncClient connection pool."""
        await self._client.aclose()

    def _parse_retry_after(self, response: httpx.Response) -> float | None:
        """Extract positive Retry-After delay in seconds from response headers."""
        raw_value = response.headers.get("retry-after")
        if raw_value is None:
            return None
        try:
            delay = float(raw_value.strip())
        except ValueError:
            return None
        return delay if delay > 0 else None

    def _calculate_backoff(self, attempt: int, retry_after: float | None) -> float:
        """Compute sleep duration honoring Retry-After or exponential backoff with jitter."""
        if retry_after is not None:
            return min(retry_after, MAX_BACKOFF_SECONDS)
        # Bounded exponential backoff with jitter avoids synchronized retry spikes across workers.
        base_delay = min(BASE_BACKOFF_SECONDS * (2**attempt), MAX_BACKOFF_SECONDS)
        jitter = random.uniform(0.0, base_delay * JITTER_RATIO)
        return base_delay + jitter

    def _build_api_error(self, response: httpx.Response) -> ClaudeAPIError:
        """Build a typed exception from an HTTP error response."""
        request_id = response.headers.get("request-id")
        message = f"Anthropic API error with status {response.status_code}"
        error_type: str | None = None
        error_code: str | None = None

        try:
            body = response.json()
        except ValueError:
            body = None

        if isinstance(body, dict):
            error_obj = body.get("error")
            if isinstance(error_obj, dict):
                if isinstance(error_obj.get("message"), str):
                    message = error_obj["message"]
                if isinstance(error_obj.get("type"), str):
                    error_type = error_obj["type"]
                if isinstance(error_obj.get("code"), str):
                    error_code = error_obj["code"]

        if response.status_code == HTTP_RATE_LIMIT_STATUS:
            if error_code == SPEND_CAP_ERROR_CODE:
                return ClaudeSpendCapError(
                    message=message,
                    retry_after=None,
                    error_code=error_code,
                    request_id=request_id,
                )
            return ClaudeRateLimitError(
                message=message,
                retry_after=self._parse_retry_after(response),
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

    def _is_retryable(self, response: httpx.Response, error: ClaudeAPIError) -> bool:
        """Decide whether a failed HTTP response warrants another attempt."""
        if isinstance(error, ClaudeSpendCapError):
            return False
        return response.status_code in RETRYABLE_STATUS_CODES

    async def create_message(
        self,
        request: MessagesRequest,
    ) -> tuple[MessagesResponse, CallTrace]:
        """Send a message request with retries and return validated response plus trace."""
        payload = request.model_dump(exclude_none=True)

        for attempt in range(self.config.max_retries + 1):
            try:
                response = await self._client.post(MESSAGES_ENDPOINT, json=payload)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt >= self.config.max_retries:
                    raise ClaudeClientError(f"Network error after retries: {exc}") from exc
                await asyncio.sleep(self._calculate_backoff(attempt, None))
                continue

            if response.is_success:
                parsed = MessagesResponse.model_validate(response.json())
                trace = build_call_trace(
                    request=request,
                    response=parsed,
                    api_version=self.config.api_version,
                    request_id=response.headers.get("request-id"),
                )
                return parsed, trace

            api_error = self._build_api_error(response)
            can_retry = self._is_retryable(response, api_error)
            if not can_retry or attempt >= self.config.max_retries:
                raise api_error

            retry_after = (
                api_error.retry_after
                if isinstance(api_error, ClaudeRateLimitError)
                else None
            )
            await asyncio.sleep(self._calculate_backoff(attempt, retry_after))

        raise ClaudeClientError("Unexpected retry loop exit.")