"""Shared fixtures: make retries instant and deterministic."""

import pytest

from month2_cli_agent import client as client_module


@pytest.fixture(autouse=True)
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Skip real waiting and record every requested delay."""
    recorded: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        recorded.append(seconds)

    monkeypatch.setattr(client_module.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(client_module.random, "uniform", lambda low, high: 0.0)
    return recorded
