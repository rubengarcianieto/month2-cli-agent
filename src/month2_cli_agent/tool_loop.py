"""Synchronous CLI chat loop with Anthropic tool calling for books and weather."""

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import anthropic
import httpx
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError("ANTHROPIC_API_KEY is not set in the environment or .env file.")

client = anthropic.Anthropic(api_key=api_key)
model = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_LIBRARY_SEARCH_URL = "https://openlibrary.org/search.json"
REQUEST_TIMEOUT = 10.0

BOOK_INFO_SCHEMA: dict[str, Any] = {
    "name": "book_info_request",
    "description": (
        "Search for books by title or ISBN to retrieve title, authors, "
        "publication year, publishers, and ISBN codes."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Book title to search for, e.g. 'Cien años de soledad'.",
            },
            "isbn": {
                "type": "string",
                "description": "ISBN-10 or ISBN-13 code, with or without hyphens.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of matching books to return (1-5).",
                "default": 3,
            },
        },
    },
}

GET_WEATHER_SCHEMA: dict[str, Any] = {
    "name": "get_weather",
    "description": "Get the current air temperature in Celsius for a given city.",
    "input_schema": {
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "Name of the city, e.g. 'Madrid' or 'Tokyo'.",
            },
        },
        "required": ["city"],
    },
}


def _normalize_title(raw_title: str) -> str:
    """Collapse whitespace and strip outer quotes from a title string."""
    cleaned = raw_title.strip().strip('"').strip("'").strip()
    return re.sub(r"\s+", " ", cleaned)


def _strip_subtitle(title: str) -> str:
    """Return the main title before common subtitle or edition delimiters."""
    for sep in (":", " - ", " — ", "("):
        if sep in title:
            candidate = title.split(sep, 1)[0].strip()
            if candidate:
                return candidate
    return title


def _query_open_library(params: dict[str, str | int]) -> dict[str, Any]:
    """Execute a search request against Open Library and extract book summaries."""
    try:
        with httpx.Client(timeout=REQUEST_TIMEOUT) as http_client:
            response = http_client.get(OPEN_LIBRARY_SEARCH_URL, params=params)
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPError as exc:
        return {"found": False, "error": f"Open Library connection/HTTP error: {exc}"}
    except ValueError:
        return {"found": False, "error": "Invalid JSON response from Open Library."}

    limit = int(params.get("limit", 3))
    books: list[dict[str, Any]] = []
    for doc in payload.get("docs", [])[:limit]:
        books.append(
            {
                "title": doc.get("title"),
                "authors": doc.get("author_name", []),
                "first_publish_year": doc.get("first_publish_year"),
                "publishers": doc.get("publisher", [])[:3],
                "isbns": doc.get("isbn", [])[:10],
            }
        )

    return {
        "found": len(books) > 0,
        "count": len(books),
        "books": books,
    }


def book_info_request(
    title: str | None = None,
    isbn: str | None = None,
    limit: int = 3,
) -> dict[str, Any]:
    """Search books by title or ISBN using Open Library and return metadata."""
    fields = "title,author_name,first_publish_year,isbn,publisher"
    safe_limit = max(1, min(limit, 5))

    cleaned_isbn = isbn.replace("-", "").replace(" ", "").strip() if isbn else None
    if cleaned_isbn:
        return _query_open_library(
            {"isbn": cleaned_isbn, "fields": fields, "limit": safe_limit}
        )

    if not title:
        return {"found": False, "error": "Provide either 'title' or 'isbn'."}

    normalized_title = _normalize_title(title)
    if not normalized_title:
        return {"found": False, "error": "Title cannot be empty."}

    result = _query_open_library(
        {"title": normalized_title, "fields": fields, "limit": safe_limit}
    )
    if result.get("error"):
        return result

    fallback_title = _strip_subtitle(normalized_title)
    if not result.get("found") and fallback_title != normalized_title:
        result = _query_open_library(
            {"title": fallback_title, "fields": fields, "limit": safe_limit}
        )

    return result


def get_weather(city: str) -> dict[str, Any]:
    """Get current temperature and location details for a city using Open-Meteo."""
    city_clean = city.strip()
    if not city_clean:
        return {"found": False, "error": "City name cannot be empty."}

    try:
        with httpx.Client(timeout=REQUEST_TIMEOUT) as http_client:
            geo_response = http_client.get(
                GEOCODING_URL,
                params={"name": city_clean, "count": 1, "language": "en"},
            )
            geo_response.raise_for_status()
            results = geo_response.json().get("results") or []

            if not results:
                return {"found": False, "error": f"City not found: {city_clean}"}

            place = results[0]
            lat = place["latitude"]
            lon = place["longitude"]

            weather_response = http_client.get(
                FORECAST_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m",
                },
            )
            weather_response.raise_for_status()
            current = weather_response.json().get("current") or {}
    except httpx.HTTPError as exc:
        return {"found": False, "error": f"Open-Meteo connection/HTTP error: {exc}"}
    except (ValueError, KeyError) as exc:
        return {"found": False, "error": f"Unexpected Open-Meteo payload: {exc}"}

    return {
        "found": True,
        "city": place.get("name", city_clean),
        "country": place.get("country"),
        "latitude": lat,
        "longitude": lon,
        "temperature_c": current.get("temperature_2m"),
    }


tools: list[dict[str, Any]] = [
    BOOK_INFO_SCHEMA,
    GET_WEATHER_SCHEMA,
]

TOOL_REGISTRY: dict[str, Any] = {
    "book_info_request": book_info_request,
    "get_weather": get_weather,
}

messages: list[dict[str, Any]] = []


def add_user_messages(messages: list[dict[str, Any]], content: Any) -> None:
    """Append a user turn to the conversation history."""
    messages.append(
        {
            "role": "user",
            "content": content,
        }
    )


def add_assistant_messages(
    messages: list[dict[str, Any]],
    response_content: Any,
) -> None:
    """Append an assistant turn, preserving text and tool_use blocks when present."""
    if isinstance(response_content, str):
        serialized_content: Any = response_content
    else:
        serialized_content = []
        for block in response_content:
            block_type = (
                block.get("type")
                if isinstance(block, dict)
                else getattr(block, "type", None)
            )
            if block_type == "text":
                text_value = (
                    block.get("text")
                    if isinstance(block, dict)
                    else getattr(block, "text", "")
                )
                serialized_content.append(
                    {
                        "type": "text",
                        "text": text_value,
                    }
                )
            elif block_type == "tool_use":
                block_id = (
                    block.get("id")
                    if isinstance(block, dict)
                    else getattr(block, "id", None)
                )
                block_name = (
                    block.get("name")
                    if isinstance(block, dict)
                    else getattr(block, "name", None)
                )
                block_input = (
                    block.get("input")
                    if isinstance(block, dict)
                    else getattr(block, "input", {})
                )
                serialized_content.append(
                    {
                        "type": "tool_use",
                        "id": block_id,
                        "name": block_name,
                        "input": block_input,
                    }
                )

    messages.append(
        {
            "role": "assistant",
            "content": serialized_content,
        }
    )


def _execute_tool_block(tool_block: Any) -> dict[str, Any]:
    """Execute a single tool_use block and return a tool_result block for Anthropic."""
    tool_id = (
        tool_block.get("id")
        if isinstance(tool_block, dict)
        else getattr(tool_block, "id", "")
    )
    tool_name = (
        tool_block.get("name")
        if isinstance(tool_block, dict)
        else getattr(tool_block, "name", "")
    )
    tool_input = (
        tool_block.get("input")
        if isinstance(tool_block, dict)
        else getattr(tool_block, "input", {})
    ) or {}

    func = TOOL_REGISTRY.get(tool_name)
    if func is None:
        return {
            "type": "tool_result",
            "tool_use_id": tool_id,
            "content": json.dumps(
                {"error": f"Unknown tool: {tool_name}"},
                ensure_ascii=False,
            ),
            "is_error": True,
        }

    try:
        result = func(**tool_input)
        return {
            "type": "tool_result",
            "tool_use_id": tool_id,
            "content": json.dumps(result, ensure_ascii=False),
            "is_error": bool(isinstance(result, dict) and result.get("error")),
        }
    except Exception as exc:
        return {
            "type": "tool_result",
            "tool_use_id": tool_id,
            "content": json.dumps(
                {"error": str(exc)},
                ensure_ascii=False,
            ),
            "is_error": True,
        }


def _rollback_incomplete_turn(messages: list[dict[str, Any]], start_len: int) -> None:
    """Remove trailing messages added during a failed turn so history stays valid."""
    del messages[start_len:]


def chat(
    messages: list[dict[str, Any]],
    system: str | None = None,
    max_tool_rounds: int = 5,
) -> str:
    """Send messages to Claude, execute any requested tools, and return final text."""
    # Keep the length before the trailing user prompt so we can roll back on failure.
    rollback_index = max(0, len(messages) - 1)

    for _ in range(max_tool_rounds):
        params: dict[str, Any] = {
            "model": model,
            "max_tokens": 1000,
            "messages": messages,
            "tools": tools,
        }
        if system:
            params["system"] = system

        try:
            response = client.messages.create(**params)
        except anthropic.APIConnectionError as exc:
            _rollback_incomplete_turn(messages, rollback_index)
            return (
                "Connection error with the Anthropic API (check your network or DNS): "
                f"{exc}"
            )
        except anthropic.RateLimitError as exc:
            _rollback_incomplete_turn(messages, rollback_index)
            return f"Anthropic rate limit or spend cap reached (429): {exc}"
        except anthropic.APIError as exc:
            _rollback_incomplete_turn(messages, rollback_index)
            return f"Anthropic API error: {exc}"

        add_assistant_messages(messages, response.content)

        tool_use_blocks = [
            block
            for block in response.content
            if (
                block.get("type")
                if isinstance(block, dict)
                else getattr(block, "type", None)
            )
            == "tool_use"
        ]

        if response.stop_reason != "tool_use" or not tool_use_blocks:
            text_parts = [
                (
                    block.get("text", "")
                    if isinstance(block, dict)
                    else getattr(block, "text", "")
                )
                for block in response.content
                if (
                    block.get("type")
                    if isinstance(block, dict)
                    else getattr(block, "type", None)
                )
                == "text"
            ]
            return "".join(text_parts).strip()

        tool_results = [_execute_tool_block(block) for block in tool_use_blocks]
        add_user_messages(messages, tool_results)

    return "Reached maximum tool rounds without a final response."


def save_history(messages: list[dict[str, Any]], directory: str = "logs") -> Path:
    """Save full conversation history, including tool calls and results, to JSON."""
    log_dir = Path(directory)
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = log_dir / f"chat_{timestamp}.json"

    file_path.write_text(
        json.dumps(messages, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return file_path


def run_chat(system: str | None = None) -> None:
    """Run the interactive chat loop with tool support and persist history on exit."""
    messages.clear()

    print("\nChat started. Type your question and press Enter.")
    print('To exit at any time, type "Q" and press Enter.\n')

    try:
        while True:
            user_input = input("You: ").strip()

            if user_input.lower() == "q":
                print("\nConversation ended.")
                break

            if not user_input:
                print('Please enter a question or type "Q" to quit.')
                continue

            if user_input.lower() == "/history":
                print(json.dumps(messages, indent=2, ensure_ascii=False))
                continue

            add_user_messages(messages, user_input)
            reply = chat(messages, system=system)

            print(f"\nClaude: {reply}")
            print('Type "Q" to quit\n')
    except KeyboardInterrupt:
        print("\nConversation interrupted by user.")
    finally:
        if messages:
            saved_path = save_history(messages)
            print(f"History saved to: {saved_path}")


if __name__ == "__main__":
    run_chat(
        system=(
            "You are a helpful assistant. Use book_info_request when asked about "
            "books or ISBNs, and get_weather when asked about current weather."
        )
    )