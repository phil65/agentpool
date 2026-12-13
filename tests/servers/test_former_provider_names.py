"""Models are found by the name their provider had when a session or client stored them."""

from typing import Any

import pytest

from agentpool import Agent, AgentPool
from agentpool.llm.model_info import ModelInfo
from agentpool_server.openai_api_server.model_choices import ModelChoices, UnknownModelError
from agentpool_server.opencode_v2_server.catalog import Catalog, ModelRef


@pytest.fixture
def agent(monkeypatch: pytest.MonkeyPatch) -> Agent[Any, str]:
    agent = Agent(name="a", model="test")
    listed = [
        ModelInfo(id="gemini-4", name="Gemini 4", provider="google", context_window=1000),
        ModelInfo(id="gpt-6", name="GPT-6", provider="openai"),
    ]

    async def models() -> list[ModelInfo]:
        return listed

    monkeypatch.setattr(agent, "get_available_models", models)
    monkeypatch.setattr(agent, "models_for_lookup", models)
    return agent


async def test_opencode_sessions_keep_their_model(agent: Agent[Any, str]) -> None:
    async with AgentPool() as pool:
        await pool.add_agent(agent)
        catalog = Catalog(pool)
        for provider in ("google-gla", "gemini", "google"):
            ref = ModelRef(provider_id=provider, id="gemini-4")
            assert await catalog.resolve_model(agent, ref) == "google:gemini-4"
        unknown = ModelRef(provider_id="openai", id="gemini-4")
        assert await catalog.resolve_model(agent, unknown) is None


async def test_openai_clients_keep_their_model(agent: Agent[Any, str]) -> None:
    choices = ModelChoices(agent)
    assert await choices.resolve("google-gla:gemini-4") == "google:gemini-4"
    assert await choices.resolve("openai:gpt-6") == "openai:gpt-6"
    with pytest.raises(UnknownModelError):
        await choices.resolve("openai:gemini-4")


async def test_the_context_window_is_found(
    agent: Agent[Any, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(type(agent), "model_name", "google-gla:gemini-4")
    monkeypatch.setattr(type(agent), "known_context_window", None)
    assert await agent.context_window() == 1000
