"""Models listed from models.dev's catalogue and a local Ollama."""

import contextlib
from datetime import datetime
import json
from typing import TYPE_CHECKING, Any, get_args

import anyenv
from pydantic_ai.providers import infer_provider_class
import pytest

from agentpool import Agent
from agentpool.llm.discovery import _PROVIDER_NAMES, current_model_id, provider_name
from agentpool.llm.model_catalog import clear_model_catalog, discover_models, find_model
from agentpool.llm.model_info import ModelInfo
from agentpool.models.agents import NativeAgentConfig
from agentpool.utils.model_capabilities import supports_vision
from agentpool_config.model_names import ModelId, ModelProvider


if TYPE_CHECKING:
    from collections.abc import Iterator


CATALOGUE = {
    "openai": {
        "models": {
            "gpt-6": {
                "name": "GPT-6",
                "description": "A model",
                "release_date": "2026-09-22",
                "modalities": {"input": ["text", "image", "pdf"], "output": ["text"]},
                "limit": {"context": 1000, "output": 100},
                "cost": {"input": 4, "output": 20, "cache_read": 0.4},
            },
            "gpt-3": {"name": "GPT-3", "status": "deprecated", "release_date": "2022-05"},
            "text-embedding-4": {"name": "Embedding 4"},
            "gpt-image": {"modalities": {"input": ["text"], "output": ["image"]}},
        }
    },
    "xai": {"models": {"grok-5": {"name": "Grok 5"}}},
    "amazon-bedrock": {"models": {"nova": {}, "broken": "not a model"}},
}


class _Http:
    """Answers anyenv's JSON requests."""

    def __init__(self) -> None:
        self.answers: dict[str, Any] = {"https://models.dev/api.json": CATALOGUE}
        self.shown: dict[str, Any] = {}

    async def get_json(self, url: str, **_: Any) -> Any:
        if url not in self.answers:
            raise ConnectionError(url)
        return self.answers[url]

    async def get_bytes(self, url: str, **_: Any) -> bytes:
        return json.dumps(await self.get_json(url)).encode()

    async def post_json(self, url: str, json_data: Any, **_: Any) -> Any:
        return self.shown[json_data["model"]]


@pytest.fixture(autouse=True)
def http(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Http]:
    fake = _Http()
    monkeypatch.setattr(anyenv, "get_json", fake.get_json)
    monkeypatch.setattr(anyenv, "get_bytes", fake.get_bytes)
    monkeypatch.setattr(anyenv, "post_json", fake.post_json)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    clear_model_catalog()
    yield fake
    clear_model_catalog()


async def test_a_model_of_models_dev() -> None:
    model = next(m for m in await discover_models(["openai"]) if m.id == "gpt-6")
    assert (model.name, model.description, model.provider) == ("GPT-6", "A model", "openai")
    assert (model.context_window, model.max_output_tokens) == (1000, 100)
    assert model.input_modalities == {"text", "image", "file"}
    assert model.created_at == datetime(2026, 9, 22)
    assert model.pricing is not None
    assert model.pricing.prompt == pytest.approx(4e-6)
    assert model.pricing.completion == pytest.approx(20e-6)
    assert model.pricing.input_cache_read == pytest.approx(0.4e-6)
    assert model.pricing.input_cache_write is None
    assert model.pydantic_ai_id == "openai:gpt-6"


async def test_the_whole_catalogue_without_unreadable_entries_and_models_that_dont_answer() -> None:
    models = {m.pydantic_ai_id: m for m in await discover_models(["models.dev"])}
    assert set(models) == {"openai:gpt-6", "openai:gpt-3", "xai:grok-5", "bedrock:nova"}
    assert models["openai:gpt-3"].is_deprecated
    assert models["openai:gpt-3"].created_at == datetime(2022, 5, 1)
    assert models["bedrock:nova"].name == "nova"


@pytest.mark.parametrize("name", ["xai", "grok"])
async def test_xai_models_have_the_id_that_runs(name: str) -> None:
    """They were listed as ``grok:``, which pydantic-ai dropped."""
    assert [m.pydantic_ai_id for m in await discover_models([name])] == ["xai:grok-5"]


@pytest.mark.parametrize("name", sorted(set(_PROVIDER_NAMES.values())))
def test_mapped_providers_are_pydantic_ais(name: str) -> None:
    with contextlib.suppress(ImportError):  # Known, its package isn't installed
        infer_provider_class(name)


async def test_models_are_listed_for_the_provider_that_can_call_them(http: _Http) -> None:
    """Some providers serve models with several APIs; pydantic-ai's provider speaks one."""
    mantle = {"provider": {"npm": "@ai-sdk/amazon-bedrock/mantle"}}
    claude = {"provider": {"npm": "@ai-sdk/anthropic"}}
    http.answers["https://models.dev/api.json"] = {
        "amazon-bedrock": {"models": {"nova": {}, "openai.gpt-6": mantle, "xai.grok-5": mantle}},
        "azure": {
            "models": {
                "gpt-6": {"provider": {"shape": "completions"}},
                "router": {"provider": {"npm": "@ai-sdk/azure"}},
                "claude-5": claude,
            }
        },
        "github-copilot": {"models": {"claude-5": claude}},
        "google-vertex": {
            "models": {
                "gemini-4": {},
                "claude-5@default": {"provider": {"npm": "@ai-sdk/google-vertex/anthropic"}},
                "meta/llama-4-maas": {"provider": {"npm": "@ai-sdk/openai-compatible"}},
            }
        },
    }
    assert {m.pydantic_ai_id for m in await discover_models(["models.dev"])} == {
        "bedrock:nova",
        "bedrock-mantle:openai.gpt-6",
        "azure:gpt-6",
        "azure:router",
        "github-copilot:claude-5",
        "google-cloud:gemini-4",
    }
    assert [m.id for m in await discover_models(["bedrock"])] == ["nova"]
    assert [m.id for m in await discover_models(["bedrock-mantle"])] == ["openai.gpt-6"]


def test_provider_names() -> None:
    assert provider_name("amazon-bedrock") == provider_name("bedrock") == "bedrock"
    assert provider_name("gemini") == provider_name("google-gla") == "google"
    assert provider_name("google-vertex") == "google-cloud"
    assert provider_name("cloudflare-workers-ai") == "cloudflare"
    assert provider_name("snowflake-cortex") == "snowflake"
    assert provider_name("anything-else") == "anything-else"
    assert current_model_id("google-gla:gemini-4") == "google:gemini-4"
    assert current_model_id("openai:ft:gpt-4o") == "openai:ft:gpt-4o"
    assert current_model_id("gemini-4") == "gemini-4"


async def test_a_source_that_fails_leaves_the_others(http: _Http) -> None:
    models = await discover_models(["openai", "ollama"])  # No Ollama runs
    assert {m.provider for m in models} == {"openai"}
    http.answers.clear()
    clear_model_catalog()
    assert await discover_models(["openai"]) == []


async def test_the_models_of_ollama(http: _Http, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://box:11434/v1")
    names = ["llava:7b", "nomic-embed"]
    http.answers["http://box:11434/api/tags"] = {"models": [{"name": name} for name in names]}
    http.shown = {
        "llava:7b": {
            "details": {"family": "llama"},
            "model_info": {"llama.context_length": 32768},
            "capabilities": ["completion", "vision"],
        },
        "nomic-embed": {"capabilities": ["embedding"]},
    }
    [model] = await discover_models(["ollama"])
    assert model == ModelInfo(
        id="llava:7b",
        name="llava:7b",
        provider="ollama",
        owned_by="llama",
        context_window=32768,
        input_modalities={"text", "image"},
    )


async def test_an_ollama_model_without_details_is_still_listed(http: _Http) -> None:
    names = ["just-deleted", "qwen4"]
    http.answers["http://localhost:11434/api/tags"] = {"models": [{"name": n} for n in names]}
    http.shown = {"qwen4": {"model_info": {"qwen4.context_length": 1000}}}
    models = await discover_models(["ollama"])
    assert [(m.id, m.context_window) for m in models] == [("just-deleted", None), ("qwen4", 1000)]


async def test_vision_support_of_ollama_models(http: _Http) -> None:
    http.answers["http://localhost:11434/api/tags"] = {"models": [{"name": "llava:7b"}]}
    http.shown = {"llava:7b": {"capabilities": ["completion", "vision"]}}
    assert await supports_vision("ollama:llava:7b")


async def test_vision_support_is_what_any_provider_says(http: _Http) -> None:
    """Makers drop models others still have, and some providers' entries are incomplete."""
    sees = {"modalities": {"input": ["text", "image"], "output": ["text"]}}
    http.answers["https://models.dev/api.json"] = {
        "a-reseller": {"models": {"claude-4": {}, "gpt-5": sees}},
        "anthropic": {"models": {"claude-4": sees}},
        "openai": {"models": {}},
    }
    assert await supports_vision("claude-4")
    assert await supports_vision("openai:gpt-5")
    assert not await supports_vision("a-reseller:claude-4")  # Its own entry counts


async def test_vision_support_comes_from_the_catalogue() -> None:
    assert await supports_vision("openai:gpt-6")
    assert await supports_vision("gpt-6")
    assert not await supports_vision("openai:gpt-3")
    assert not await supports_vision("grok:grok-5")
    assert not await supports_vision("no-such-model")
    assert not await supports_vision(None)


async def test_a_model_is_found_by_its_former_provider_name() -> None:
    models = await discover_models(["models.dev"])
    found = find_model(models, "grok:grok-5")
    assert found is not None
    assert found.pydantic_ai_id == "xai:grok-5"
    assert find_model(models, "openai:grok-5") is None


async def test_a_picker_leaves_out_deprecated_models() -> None:
    agent = Agent(name="a", model="test", providers=["openai"])
    assert [m.id for m in await agent.get_available_models() or []] == ["gpt-6"]
    assert {m.id for m in await agent.models_for_lookup() or []} == {"gpt-6", "gpt-3"}


def test_configs_take_listed_and_other_providers() -> None:
    for providers in (["models.dev"], ["openai", "ollama"], ["gemini"], ["some-new-one"]):
        config = NativeAgentConfig(model="test", model_providers=providers)
        assert config.model_providers == providers
    assert {"models.dev", "ollama", "openai", "xai"} <= set(get_args(ModelProvider))
    prefixes = {model.split(":")[0] for model in get_args(ModelId)}
    assert prefixes == set(get_args(ModelProvider)) - {"models.dev", "ollama"}
