"""Send one real message to the API, print output, and append trace JSON."""

import asyncio
from pathlib import Path

from dotenv import load_dotenv

from month2_cli_agent.client import ClaudeClient
from month2_cli_agent.config import ClientConfig
from month2_cli_agent.models import MessageItem, MessagesRequest

TRACE_FILE = Path("smoke_traces.jsonl")


async def main() -> None:
    """Run one request, show response fields, and append the call trace."""
    load_dotenv()
    config = ClientConfig.from_env()
    request = MessagesRequest(
        model=config.default_model,
        max_tokens=256,
        messages=[MessageItem(role="user", content="Say hello in five words.")],
    )
    async with ClaudeClient(config) as client:
        response, trace = await client.create_message_with_trace(request)

    with TRACE_FILE.open("a", encoding="utf-8") as handle:
        handle.write(trace.model_dump_json() + "\n")

    print("Text:", response.text)
    print("Model:", response.model)
    print("Stop reason:", response.stop_reason)
    print("Block types:", [block.type for block in response.content])
    print("Usage:", response.usage)
    print("Trace saved to:", TRACE_FILE)


if __name__ == "__main__":
    asyncio.run(main())