"""Custom exceptions for the Anthropic async client."""

HTTP_RATE_LIMIT_STATUS = 429
RATE_LIMIT_ERROR_TYPE = "rate_limit_error"


class ClaudeClientError(Exception):
    """Base exception for all Claude client failures."""


class ClaudeAPIError(ClaudeClientError):
    """Raised when the API returns an HTTP error response."""

    def __init__(
        self,
        message: str,
        status_code: int,
        error_type: str | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
    ) -> None:
        """Store HTTP status and structured Anthropic error metadata."""
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.error_code = error_code
        self.request_id = request_id


class ClaudeRateLimitError(ClaudeAPIError):
    """Raised on 429 rate limits, carrying optional retry-after seconds."""

    def __init__(
        self,
        message: str,
        retry_after: float | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
    ) -> None:
        """Store retry delay and error code to separate rate limits from spend caps."""
        super().__init__(
            message=message,
            status_code=HTTP_RATE_LIMIT_STATUS,
            error_type=RATE_LIMIT_ERROR_TYPE,
            error_code=error_code,
            request_id=request_id,
        )
        self.retry_after = retry_after


class ClaudeSpendCapError(ClaudeRateLimitError):
    """Raised when the monthly spend cap is reached and retries will fail."""
    