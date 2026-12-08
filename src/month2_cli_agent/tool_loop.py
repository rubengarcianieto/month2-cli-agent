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
    TextBlock,
    ToolDefinition,
    ToolResultBlock,
    ToolUseBlock,
)

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
REQUEST_TIMEOUT_SECONDS = 10.0
MAX_TOOL_TURNS = 3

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


def fetch_temperature(city: str) -> str:
    """Fetch current temperature for a city from Open-Meteo using synchronous httpx."""
    cleaned_city = city.strip()
    if not cleaned_city:
        return "Error: city name cannot be empty"

    try:
        with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as http_client:
            geo_response = http_client.get(
                GEOCODING_URL,
                params={"name": cleaned_city, "count": 1},
            )
            geo_response.raise_for_status()
            results = geo_response.json().get("results") or []
            if not results:
                return f"Error: city '{cleaned_city}' not found"

            place = results[0]
            lat = place["latitude"]
            lon = place["longitude"]

            forecast_response = http_client.get(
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
        return f"Error: weather request failed — {exc}"
    except (ValueError, KeyError) as exc:
        return f"Error: unexpected weather response — {exc}"

    if temperature is None:
        return f"Error: temperature unavailable for '{cleaned_city}'"
    return f"{temperature}°C"


def execute_tool(name: str, raw_input: dict[str, object]) -> str:
    """Validate args and run the named tool. Returns a string result."""
    if name == "get_weather":
        args = WeatherArgs.model_validate(raw_input)
        return fetch_temperature(args.city)
    if name == "add_numbers":
        args = AddArgs.model_validate(raw_input)
        return str(args.a + args.b)
    raise ValueError(f"Unknown tool: {name}")


def response_content_to_message_parts(blocks: list[ContentBlock]) -> list[ContentPart]:
    """Convert response ContentBlock items into MessageItem ContentPart blocks."""
    parts: list[ContentPart] = []
    for block in blocks:
        if block.type == "text":
            parts.append(TextBlock(type="text", text=block.text or ""))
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
    return parts


async def run_tool_loop(user_message: str, config: ClientConfig) -> str:
    """Run the tool-calling loop and return the final text response."""
    messages: list[MessageItem] = [MessageItem(role="user", content=user_message)]
    turn = 0

    async with ClaudeClient(config) as client:
        while True:
            if turn >= MAX_TOOL_TURNS:
                raise RuntimeError("Tool loop exceeded maximum turns without end_turn")

            request = MessagesRequest(
                model=config.default_model,
                max_tokens=1024,
                tools=list(TOOLS.values()),
                messages=messages,
            )
            response = await client.create_message(request)

            if response.stop_reason == "end_turn":
                return response.text

            if response.stop_reason == "tool_use":
                turn += 1

                assistant_parts = response_content_to_message_parts(response.content)
                messages.append(MessageItem(role="assistant", content=assistant_parts))

                tool_results: list[ContentPart] = []
                for block in response.content:
                    if block.type == "tool_use":
                        tool_id = block.id or ""
                        tool_name = block.name or ""
                        raw_input = block.input or {}
                        try:
                            output = execute_tool(tool_name, raw_input)
                        except (ValidationError, ValueError) as exc:
                            output = f"Error: invalid arguments or tool — {exc}"
                        tool_results.append(
                            ToolResultBlock(
                                type="tool_result",
                                tool_use_id=tool_id,
                                content=output,
                            )
                        )

                messages.append(MessageItem(role="user", content=tool_results))
                continue

            raise RuntimeError(f"Unexpected stop_reason: {response.stop_reason}")


async def main() -> None:
    """Run a quick manual check of the tool loop."""
    load_dotenv()
    config = ClientConfig.from_env()
    prompt = "What is the current temperature in Madrid and what is 17 + 25?"
    answer = await run_tool_loop(prompt, config)
    print(answer)


if __name__ == "__main__":
    asyncio.run(main())