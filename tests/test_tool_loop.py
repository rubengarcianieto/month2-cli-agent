"""Tests for the tool-calling loop, using a scripted fake API."""

import json

import httpx
import pytest

from month2_cli_agent import tool_loop
from month2_cli_agent.client import ClaudeClient
from month2_cli_agent.config import ClientConfig
from month2_cli_agent.tool_loop import (
    MAX_TOOL_TURNS,
    ToolExecutionError,
    run_tool_loop,
)


class ScriptedHandler:
    """Mock transport handler: returns queued responses and records bodies."""

    def __init__(self, items: list[httpx.Response]) -> None:
        self.items = items
        self.bodies: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if len(self.bodies) >= len(self.items):
            raise AssertionError("Unexpected extra request")
        self.bodies.append(json.loads(request.content))
        return self.items[len(self.bodies) - 1]


def make_client(handler: ScriptedHandler) -> ClaudeClient:
    """Build a client wired to the scripted fake API."""
    config = ClientConfig(api_key="test-key")
    return ClaudeClient(config, transport=httpx.MockTransport(handler))


def api_response(stop_reason: str, content: list[dict]) -> httpx.Response:
    """Build a valid 200 response with the given stop reason and blocks."""
    return httpx.Response(
        200,
        json={
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "test-model",
            "content": content,
            "stop_reason": stop_reason,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )


def tool_use_block(tool_id: str, name: str, tool_input: dict) -> dict:
    """Build a tool_use content block."""
    return {"type": "tool_use", "id": tool_id, "name": name, "input": tool_input}


def final_answer(text: str) -> httpx.Response:
    """Build an end_turn response with plain text."""
    return api_response("end_turn", [{"type": "text", "text": text}])


def add_round(tool_id: str) -> httpx.Response:
    """Build a tool_use response that asks for add_numbers(1, 2)."""
    block = tool_use_block(tool_id, "add_numbers", {"a": 1, "b": 2})
    return api_response("tool_use", [block])


def last_tool_results(handler: ScriptedHandler, request_index: int) -> list[dict]:
    """Return the tool_result blocks sent in the given request."""
    return handler.bodies[request_index]["messages"][-1]["content"]


async def test_direct_answer_makes_one_request() -> None:
    """With no tool needed, the loop sends a single request."""
    handler = ScriptedHandler([final_answer("Hi")])
    async with make_client(handler) as client:
        answer = await run_tool_loop("hello", client, "test-model")

    assert answer == "Hi"
    assert len(handler.bodies) == 1


async def test_one_tool_round_returns_result_to_model() -> None:
    """The tool result goes back in a user message with the right id."""
    handler = ScriptedHandler([add_round("toolu_1"), final_answer("It is 3")])
    async with make_client(handler) as client:
        answer = await run_tool_loop("add", client, "test-model")

    assert answer == "It is 3"
    assert len(handler.bodies) == 2
    result = last_tool_results(handler, 1)[0]
    assert result["type"] == "tool_result"
    assert result["tool_use_id"] == "toolu_1"
    assert result["content"] == "3.0"
    assert "is_error" not in result


async def test_parallel_tool_calls_share_one_user_message() -> None:
    """Two tool_use blocks in one turn produce two results in one message."""
    blocks = [
        tool_use_block("toolu_a", "add_numbers", {"a": 1, "b": 1}),
        tool_use_block("toolu_b", "add_numbers", {"a": 2, "b": 2}),
    ]
    handler = ScriptedHandler([api_response("tool_use", blocks), final_answer("ok")])
    async with make_client(handler) as client:
        await run_tool_loop("add", client, "test-model")

    results = last_tool_results(handler, 1)
    assert [r["tool_use_id"] for r in results] == ["toolu_a", "toolu_b"]
    assert [r["content"] for r in results] == ["2.0", "4.0"]


async def test_invalid_arguments_become_an_error_result() -> None:
    """Bad arguments do not crash the loop; the model sees a short error."""
    block = tool_use_block("toolu_1", "add_numbers", {"a": "x", "b": 4})
    handler = ScriptedHandler([api_response("tool_use", [block]), final_answer("ok")])
    async with make_client(handler) as client:
        answer = await run_tool_loop("add", client, "test-model")

    assert answer == "ok"
    result = last_tool_results(handler, 1)[0]
    assert result["is_error"] is True
    assert result["content"].startswith("invalid arguments for add_numbers")
    assert "errors.pydantic.dev" not in result["content"]


async def test_unknown_tool_becomes_an_error_result() -> None:
    """An invented tool name is reported to the model, not raised."""
    block = tool_use_block("toolu_1", "nope", {})
    handler = ScriptedHandler([api_response("tool_use", [block]), final_answer("ok")])
    async with make_client(handler) as client:
        await run_tool_loop("go", client, "test-model")

    result = last_tool_results(handler, 1)[0]
    assert result["is_error"] is True
    assert result["content"] == "unknown tool 'nope'"


async def test_tool_failure_becomes_an_error_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ToolExecutionError raised by a tool is sent back with is_error."""

    async def failing_fetch(city: str) -> str:
        raise ToolExecutionError(f"city '{city}' not found")

    monkeypatch.setattr(tool_loop, "fetch_temperature", failing_fetch)
    block = tool_use_block("toolu_1", "get_weather", {"city": "Atlantis"})
    handler = ScriptedHandler([api_response("tool_use", [block]), final_answer("ok")])
    async with make_client(handler) as client:
        await run_tool_loop("weather", client, "test-model")

    result = last_tool_results(handler, 1)[0]
    assert result["is_error"] is True
    assert result["content"] == "city 'Atlantis' not found"


async def test_max_tool_rounds_still_allow_a_final_answer() -> None:
    """MAX_TOOL_TURNS rounds of tools may be followed by the final answer."""
    rounds = [add_round(f"toolu_{i}") for i in range(MAX_TOOL_TURNS)]
    handler = ScriptedHandler([*rounds, final_answer("done")])
    async with make_client(handler) as client:
        answer = await run_tool_loop("go", client, "test-model")

    assert answer == "done"
    assert len(handler.bodies) == MAX_TOOL_TURNS + 1


async def test_too_many_tool_rounds_raise() -> None:
    """One more tool round than allowed stops the loop with an error."""
    rounds = [add_round(f"toolu_{i}") for i in range(MAX_TOOL_TURNS + 1)]
    handler = ScriptedHandler(rounds)
    async with make_client(handler) as client:
        with pytest.raises(RuntimeError, match="maximum tool turns"):
            await run_tool_loop("go", client, "test-model")

    assert len(handler.bodies) == MAX_TOOL_TURNS + 1


async def test_thinking_blocks_are_sent_back_unchanged() -> None:
    """Thinking blocks return before the tool_use block, with their signature."""
    blocks = [
        {"type": "thinking", "thinking": "hmm", "signature": "sig123"},
        {"type": "redacted_thinking", "data": "opaque"},
        tool_use_block("toolu_1", "add_numbers", {"a": 1, "b": 2}),
    ]
    handler = ScriptedHandler([api_response("tool_use", blocks), final_answer("ok")])
    async with make_client(handler) as client:
        await run_tool_loop("add", client, "test-model")

    assistant = handler.bodies[1]["messages"][1]
    assert assistant["role"] == "assistant"
    assert assistant["content"][0] == {
        "type": "thinking",
        "thinking": "hmm",
        "signature": "sig123",
    }
    assert assistant["content"][1] == {"type": "redacted_thinking", "data": "opaque"}
    assert assistant["content"][2]["type"] == "tool_use"


async def test_unsupported_block_type_fails_loudly() -> None:
    """An unknown block type raises instead of being silently dropped."""
    blocks = [{"type": "mystery", "foo": 1}, tool_use_block("t", "add_numbers", {})]
    handler = ScriptedHandler([api_response("tool_use", blocks)])
    async with make_client(handler) as client:
        with pytest.raises(ValueError, match="Unsupported content block type"):
            await run_tool_loop("go", client, "test-model")


async def test_truncated_answer_raises() -> None:
    """A max_tokens stop is an error, not a silent partial answer."""
    handler = ScriptedHandler(
        [api_response("max_tokens", [{"type": "text", "text": "cut"}])]
    )
    async with make_client(handler) as client:
        with pytest.raises(RuntimeError, match="max_tokens"):
            await run_tool_loop("go", client, "test-model")
