# month2-cli-agent

Month 2 of the SNAIL study plan: a hand-built async client for the Claude
API, a tool-calling loop and a command-line assistant.

## Status

Work in progress (month 2, week 1). Implemented so far:

- Async client for the Claude Messages API with retries, backoff and
  typed errors, tested offline with mocked responses.
- Request and response models validated with pydantic.

Planned: tool-calling loop, command-line assistant and per-call
traceability.

## Setup

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/).

    uv sync
    cp .env.example .env

## Run the tests

    uv run pytest -v
