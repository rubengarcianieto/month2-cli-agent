"""Async tool-calling loop built on top of ClaudeClient and Pydantic message schemas."""

import asyncio

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

from month2_cli_agent.client import ClaudeClient
from month2_cli_agent.config import ClientConfig
from month2_cli_agent.models import (
    ContentBlock,
    ContentPart,
    MessageItem,
    MessagesRequest,
    RedactedThinkingBlock,
    TextBlock,
    ThinkingBlock,
    ToolDefinition,
    ToolResultBlock,
    ToolUseBlock,
)

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
REQUEST_TIMEOUT_SECONDS = 10.0
MAX_TOOL_TURNS = 3
MAX_OUTPUT_TOKENS = 2048

TOOLS: dict[str, ToolDefinition] = {
    "get_weather": ToolDefinition(
        name="get_weather",
        description="Get the current air temperature in Celsius for a given city.",
        input_schema={
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name, e.g. Madrid",
                },
            },
            "required": ["city"],
        },
    ),
    "add_numbers": ToolDefinition(
        name="add_numbers",
        description="Add two numbers together and return the sum as a string.",
        input_schema={
            "type": "object",
            "properties": {
                "a": {"type": "number"},
                "b": {"type": "number"},
            },
            "required": ["a", "b"],
        },
    ),
}


class WeatherArgs(BaseModel):
    """Validated arguments for the get_weather tool."""

    city: str


class AddArgs(BaseModel):
    """Validated arguments for the add_numbers tool."""

    a: float
    b: float


class ToolExecutionError(Exception):
    """A tool failed in an expected way; the message is shown to the model."""


async def fetch_temperature(city: str) -> str:
    """Fetch the current temperature for a city from Open-Meteo."""
    cleaned_city = city.strip()
    if not cleaned_city:
        raise ToolExecutionError("city name cannot be empty")

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as http_client:
            geo_response = await http_client.get(
                GEOCODING_URL,
                params={"name": cleaned_city, "count": 1},
            )
            geo_response.raise_for_status()
            results = geo_response.json().get("results") or []
            if not results:
                raise ToolExecutionError(f"city '{cleaned_city}' not found")

            place = results[0]
            lat = place["latitude"]
            lon = place["longitude"]

            forecast_response = await http_client.get(
                FORECAST_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m",
                },
            )
            forecast_response.raise_for_status()
            current_data = forecast_response.json().get("current") or {}
            temperature = current_data.get("temperature_2m")
    except httpx.HTTPError as exc:
        raise ToolExecutionError(f"weather request failed: {exc}") from exc
    except (ValueError, KeyError) as exc:
        raise ToolExecutionError(f"unexpected weather response: {exc}") from exc

    if temperature is None:
        raise ToolExecutionError(f"temperature unavailable for '{cleaned_city}'")
    return f"{temperature}°C"


async def execute_tool(name: str, raw_input: dict[str, object]) -> str:
    """Validate args and run the named tool. Returns a string result."""
    if name == "get_weather":
        args = WeatherArgs.model_validate(raw_input)
        return await fetch_temperature(args.city)
    if name == "add_numbers":
        args = AddArgs.model_validate(raw_input)
        return str(args.a + args.b)
    raise ToolExecutionError(f"unknown tool '{name}'")


def format_validation_error(tool_name: str, error: ValidationError) -> str:
    """Summarise a validation error in one short line for the model."""
    problems = []
    for item in error.errors():
        field = ".".join(str(part) for part in item["loc"])
        problems.append(f"{field}: {item['msg']}")
    joined = "; ".join(problems)
    return f"invalid arguments for {tool_name} ({joined})"


async def run_one_tool(part: ToolUseBlock) -> ToolResultBlock:
    """Run one requested tool call and wrap the outcome in a ToolResultBlock."""
    is_error: bool | None = None
    try:
        output = await execute_tool(part.name, part.input)
    except ValidationError as exc:
        output = format_validation_error(part.name, exc)
        is_error = True
    except ToolExecutionError as exc:
        output = str(exc)
        is_error = True
    return ToolResultBlock(
        type="tool_result",
        tool_use_id=part.id,
        content=output,
        is_error=is_error,
    )


def response_content_to_message_parts(blocks: list[ContentBlock]) -> list[ContentPart]:
    """Convert response blocks into message parts, keeping every block."""
    parts: list[ContentPart] = []
    for block in blocks:
        if block.type == "text":
            parts.append(TextBlock(type="text", text=block.text or ""))
        elif block.type == "thinking":
            if block.signature is None:
                raise ValueError(f"Incomplete thinking block in response: {block}")
            parts.append(
                ThinkingBlock(
                    type="thinking",
                    thinking=block.thinking or "",
                    signature=block.signature,
                )
            )
        elif block.type == "redacted_thinking":
            if block.data is None:
                raise ValueError(f"Incomplete redacted_thinking block: {block}")
            parts.append(
                RedactedThinkingBlock(type="redacted_thinking", data=block.data)
            )
        elif block.type == "tool_use":
            if block.id is None or block.name is None or block.input is None:
                raise ValueError(f"Incomplete tool_use block in response: {block}")
            parts.append(
                ToolUseBlock(
                    type="tool_use",
                    id=block.id,
                    name=block.name,
                    input=block.input,
                )
            )
        else:
            raise ValueError(f"Unsupported content block type: {block.type}")
    return parts


async def run_tool_loop(user_message: str, client: ClaudeClient, model: str) -> str:
    """Run the tool-calling loop and return the final text response."""
    messages: list[MessageItem] = [MessageItem(role="user", content=user_message)]
    turn = 0

    while True:
        request = MessagesRequest(
            model=model,
            max_tokens=MAX_OUTPUT_TOKENS,
            tools=list(TOOLS.values()),
            messages=messages,
        )
        response = await client.create_message(request)

        if response.stop_reason == "end_turn":
            return response.text
        if response.stop_reason != "tool_use":
            raise RuntimeError(f"Unexpected stop_reason: {response.stop_reason}")

        turn += 1
        if turn > MAX_TOOL_TURNS:
            raise RuntimeError("Tool loop exceeded maximum tool turns")

        assistant_parts = response_content_to_message_parts(response.content)
        messages.append(MessageItem(role="assistant", content=assistant_parts))

        tool_results: list[ContentPart] = []
        for part in assistant_parts:
            if isinstance(part, ToolUseBlock):
                tool_results.append(await run_one_tool(part))
        messages.append(MessageItem(role="user", content=tool_results))


async def main() -> None:
    """Run a quick manual check of the tool loop."""
    load_dotenv()
    config = ClientConfig.from_env()
    prompt = "What is the current temperature in Madrid and what is 17 + 25?"
    async with ClaudeClient(config) as client:
        answer = await run_tool_loop(prompt, client, config.default_model)
    print(answer)


if __name__ == "__main__":
    asyncio.run(main())