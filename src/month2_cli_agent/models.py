"""Pydantic schemas for Anthropic Messages API requests and responses."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolUseBlock(BaseModel):
    """A tool call requested by the assistant."""

    type: Literal["tool_use"]
    id: str
    name: str
    input: dict[str, object]


class ToolResultBlock(BaseModel):
    """The result of a tool execution, sent back to the assistant."""

    type: Literal["tool_result"]
    tool_use_id: str
    content: str
    is_error: bool | None = None
    

class TextBlock(BaseModel):
    """A plain text block in a message."""

    type: Literal["text"]
    text: str

class ThinkingBlock(BaseModel):
    """A thinking block, returned to the API exactly as received."""

    type: Literal["thinking"]
    thinking: str
    signature: str


class RedactedThinkingBlock(BaseModel):
    """A redacted thinking block, returned to the API exactly as received."""

    type: Literal["redacted_thinking"]
    data: str


ContentPart = (
    TextBlock | ThinkingBlock | RedactedThinkingBlock | ToolUseBlock | ToolResultBlock
)


class ToolDefinition(BaseModel):
    """A tool that the model can call."""

    name: str
    description: str
    input_schema: dict[str, object]


class MessageItem(BaseModel):
    """Single conversational turn sent to the Messages API."""

    role: Literal["user", "assistant"]
    content: str | list[ContentPart]


class MessagesRequest(BaseModel):
    """Validated request payload for POST /v1/messages."""

    model: str
    max_tokens: int = Field(gt=0)
    messages: list[MessageItem] = Field(min_length=1)
    system: str | None = None
    tools: list[ToolDefinition] | None = None


class ContentBlock(BaseModel):
    """Single content block returned inside an assistant message."""

    # Ignore extra fields to stay resilient to additive API response changes.
    model_config = ConfigDict(extra="ignore")

    type: str
    text: str | None = None
    id: str | None = None
    name: str | None = None
    input: dict[str, object] | None = None
    thinking: str | None = None
    signature: str | None = None
    data: str | None = None


class UsageInfo(BaseModel):
    """Token usage metrics reported by the API."""

    model_config = ConfigDict(extra="ignore")

    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


class MessagesResponse(BaseModel):
    """Validated response payload from POST /v1/messages."""

    model_config = ConfigDict(extra="ignore")

    id: str
    type: Literal["message"]
    role: Literal["assistant"]
    model: str
    content: list[ContentBlock]
    stop_reason: str | None = None
    usage: UsageInfo

    @property
    def text(self) -> str:
        """Concatenate text fields across response content blocks."""
        return "".join(block.text for block in self.content if block.text is not None)