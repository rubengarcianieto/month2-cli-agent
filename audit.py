"""Base call traceability helpers (model, prompt hash, UTC timestamp)."""

import hashlib
import json
from datetime import UTC, datetime

from pydantic import BaseModel

from month2_cli_agent.models import MessagesRequest, MessagesResponse


class CallTrace(BaseModel):
    """Audit metadata record for a single LLM API call."""

    timestamp_utc: str
    requested_model: str
    resolved_model: str
    api_version: str
    prompt_sha256: str
    input_tokens: int
    output_tokens: int
    stop_reason: str | None = None
    request_id: str | None = None


def compute_prompt_hash(request: MessagesRequest) -> str:
    """Compute a deterministic SHA-256 hash for the prompt payload."""
    # Sort keys and disable ASCII escaping so identical prompts always produce the same hash.
    canonical_payload = json.dumps(
        {
            "system": request.system,
            "messages": [msg.model_dump() for msg in request.messages],
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()


def build_call_trace(
    request: MessagesRequest,
    response: MessagesResponse,
    api_version: str,
    request_id: str | None = None,
) -> CallTrace:
    """Create a traceability record combining request hash and response metadata."""
    return CallTrace(
        timestamp_utc=datetime.now(UTC).isoformat(),
        requested_model=request.model,
        resolved_model=response.model,
        api_version=api_version,
        prompt_sha256=compute_prompt_hash(request),
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        stop_reason=response.stop_reason,
        request_id=request_id,
    )