"""Tests for the process-wide model catalogue cache of native agents."""

import asyncio
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from agentpool import Agent
from agentpool.llm import discovery as discovery_module, model_catalog
from agentpool.llm.model_catalog import clear_model_catalog, discover_models
from agentpool.llm.model_info import ModelInfo


if TYPE_CHECKING:
    from collections.abc import Iterator


MAX_AGE = timedelta(days=200)


class FakeDiscovery:
    """Stand-in for ``fetch_models`` that counts its fetches."""

    def __init__(self, models: list[ModelInfo]) -> None:
        self.models = models
        self.calls: list[str] = []
        self.release = asyncio.Event()
        self.release.set()

    async def __call__(self, source: str) -> list[ModelInfo]:
        self.calls.append(source)
        await self.release.wait()
        return [m for m in self.models if (m.provider == "ollama") == (source == "ollama")]


@pytest.fixture(autouse=True)
def _empty_catalog() -> Iterator[None]:
    clear_model_catalog()
    yield
    clear_model_catalog()


@pytest.fixture
def discovery(monkeypatch: pytest.MonkeyPatch) -> FakeDiscovery:
    fake = FakeDiscovery([ModelInfo(id="gpt-x", name="GPT X", context_window=1000)])
    monkeypatch.setattr(discovery_module, "fetch_models", fake)
    return fake


async def test_catalogue_is_fetched_once(discovery: FakeDiscovery) -> None:
    first = await discover_models(["models.dev"], max_age=MAX_AGE)
    second = await discover_models(["models.dev"], max_age=MAX_AGE)
    assert [m.id for m in first] == [m.id for m in second] == ["gpt-x"]
    assert discovery.calls == ["models.dev"]


async def test_callers_get_their_own_list(discovery: FakeDiscovery) -> None:
    first = await discover_models(["models.dev"], max_age=MAX_AGE)
    first.clear()
    assert len(await discover_models(["models.dev"], max_age=MAX_AGE)) == 1


async def test_providers_share_the_catalogue(discovery: FakeDiscovery) -> None:
    """Each choice of providers used to read all of models.dev again."""
    discovery.models = _of("openai", "google", "anthropic", "ollama")

    async def listed(*providers: str) -> list[str]:
        return [m.provider for m in await discover_models(providers)]

    assert await listed("openai") == ["openai"]
    assert await listed("gemini", "openai") == ["openai", "google"]  # Also by a former name
    assert await listed("models.dev") == ["openai", "google", "anthropic"]
    assert await listed("models.dev", "ollama") == ["openai", "google", "anthropic", "ollama"]
    assert await listed("ollama") == ["ollama"]
    assert discovery.calls == ["models.dev", "ollama"]


async def test_the_local_list_is_read_again_sooner(
    discovery: FakeDiscovery, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1000.0
    monkeypatch.setattr(model_catalog, "_clock", lambda: now)
    discovery.models = _of("openai", "ollama")
    await discover_models(["models.dev", "ollama"])
    now += model_catalog.OLLAMA_TTL_SECONDS + 1
    await discover_models(["models.dev", "ollama"])
    assert discovery.calls == ["models.dev", "ollama", "ollama"]


async def test_empty_result_is_retried_after_a_short_pause(
    discovery: FakeDiscovery, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed fetch is remembered briefly: offline, callers don't each wait for a timeout."""
    now = 1000.0
    monkeypatch.setattr(model_catalog, "_clock", lambda: now)
    discovery.models = []  # As when every source failed
    assert await discover_models(["models.dev"], max_age=MAX_AGE) == []
    discovery.models = [ModelInfo(id="gpt-x", name="GPT X")]
    assert await discover_models(["models.dev"], max_age=MAX_AGE) == []
    assert len(discovery.calls) == 1
    now += model_catalog.FAILED_FETCH_TTL_SECONDS + 1
    assert len(await discover_models(["models.dev"], max_age=MAX_AGE)) == 1
    assert len(discovery.calls) == 2


async def test_concurrent_callers_share_one_fetch(discovery: FakeDiscovery) -> None:
    discovery.release.clear()
    lookups = [
        asyncio.create_task(discover_models(["models.dev"], max_age=MAX_AGE)) for _ in range(5)
    ]
    await asyncio.sleep(0)
    discovery.release.set()
    results = await asyncio.gather(*lookups)
    assert all(len(models) == 1 for models in results)
    assert len(discovery.calls) == 1


async def test_catalogue_is_refetched_after_ttl(
    discovery: FakeDiscovery, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1000.0
    monkeypatch.setattr(model_catalog, "_clock", lambda: now)
    await discover_models(["models.dev"], max_age=MAX_AGE)
    now += model_catalog.CATALOG_TTL_SECONDS
    await discover_models(["models.dev"], max_age=MAX_AGE)
    assert len(discovery.calls) == 1
    now += 1
    await discover_models(["models.dev"], max_age=MAX_AGE)
    assert len(discovery.calls) == 2


async def test_agents_share_the_catalogue(discovery: FakeDiscovery) -> None:
    first = Agent(name="first", model="test")
    second = Agent(name="second", model="test")
    models = await first.get_available_models()
    assert models is not None
    assert [m.id for m in models] == ["gpt-x"]
    await second.get_available_models()
    assert discovery.calls == ["models.dev"]


async def test_one_fetch_serves_pickers_and_lookups(discovery: FakeDiscovery) -> None:
    old = datetime.now() - timedelta(days=400)
    discovery.models = [
        ModelInfo(id="new", name="New"),
        ModelInfo(id="old", name="Old", created_at=old),
    ]
    recent = await discover_models(["models.dev"], max_age=MAX_AGE)
    everything = await discover_models(["models.dev"])
    assert [m.id for m in recent] == ["new"]  # Pickers leave old models out
    assert [m.id for m in everything] == ["new", "old"]
    assert discovery.calls == ["models.dev"]


async def test_old_models_context_window_is_found(discovery: FakeDiscovery) -> None:
    old = datetime.now() - timedelta(days=400)
    discovery.models = [
        ModelInfo(id="test", name="Old", provider="test", created_at=old, context_window=5000)
    ]
    agent = Agent(name="a", model="test")
    picker = await agent.get_available_models()
    assert picker == []  # Too old for the picker
    assert await agent.context_window() == 5000  # Still found for the lookup
    assert agent.known_context_window == 5000


def test_bundled_price_data_knows_context_windows() -> None:
    from agentpool.utils.model_capabilities import context_window_of

    assert context_window_of("openai:gpt-4o") == 128_000
    assert context_window_of("anthropic:claude-sonnet-4-5-20250929") == 200_000  # Dated name
    assert context_window_of("gpt-4o-mini") == 128_000  # No provider
    assert context_window_of("function:stream") is None


def _of(*providers: str) -> list[ModelInfo]:
    return [ModelInfo(id="m", name="M", provider=provider) for provider in providers]


async def _picker(agent: Agent[None, str]) -> list[str]:
    models = await agent.get_available_models()
    assert models is not None
    return [m.provider for m in models]


@pytest.fixture
def _only_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("ANTHROPIC_API_KEY", "MISTRAL_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "key")


@pytest.mark.usefixtures("_only_openai_key")
async def test_the_picker_has_the_models_of_providers_with_a_key(discovery: FakeDiscovery) -> None:
    discovery.models = _of("openai", "anthropic", "some-reseller", "another")
    agent = Agent(name="a", model="test")
    assert await _picker(agent) == ["openai"]
    # A model's details are found whatever its provider
    assert len(await agent.models_for_lookup() or []) == 4


async def test_without_any_key_the_picker_has_all_supported_providers(
    discovery: FakeDiscovery, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    discovery.models = _of("openai", "anthropic", "google", "some-reseller", "another")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    agent = Agent(name="a", model="test")
    assert await _picker(agent) == ["openai", "anthropic", "google"]


@pytest.mark.usefixtures("_only_openai_key")
async def test_providers_chosen_in_the_config_are_not_filtered(discovery: FakeDiscovery) -> None:
    """Their key may be set elsewhere, e.g. in a model config."""
    discovery.models = _of("openai", "anthropic", "some-reseller")
    agent = Agent(name="a", model="test", providers=["anthropic", "some-reseller"])
    assert await _picker(agent) == ["anthropic", "some-reseller"]


@pytest.mark.usefixtures("_only_openai_key")
async def test_providers_are_checked_once_per_catalogue(
    discovery: FakeDiscovery, monkeypatch: pytest.MonkeyPatch
) -> None:
    discovery.models = _of("openai", "anthropic")
    agent = Agent(name="a", model="test")
    assert await _picker(agent) == ["openai"]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    assert await _picker(agent) == ["openai"]
    clear_model_catalog()
    assert await _picker(agent) == ["openai", "anthropic"]
