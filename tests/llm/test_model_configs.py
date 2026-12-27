"""Tests for provider-specific model configs."""

from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel
import pytest

from agentpool.llm import infer_model
from agentpool_config.model_configs import (
    AnthropicModelConfig,
    GeminiModelConfig,
    OpenAICompatibleModelConfig,
    OpenAIModelConfig,
    OpenRouterModelConfig,
)


@pytest.fixture(autouse=True)
def _anthropic_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test_key")


def test_anthropic_config_with_bare_identifier() -> None:
    """A bare identifier gets the anthropic provider prefix."""
    model = AnthropicModelConfig(identifier="claude-haiku-4-5").get_model()
    assert isinstance(model, AnthropicModel)
    assert model.model_name == "claude-haiku-4-5"


def test_gemini_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """GeminiModelConfig resolves to pydantic-ai's google provider."""
    monkeypatch.setenv("GOOGLE_API_KEY", "test_key")
    model = GeminiModelConfig(identifier="gemini-2.5-flash").get_model()
    assert isinstance(model, GoogleModel)
    assert model.model_name == "gemini-2.5-flash"


@pytest.mark.parametrize("prefix", ["gemini", "google-gla", "google"])
def test_google_api_prefixes(monkeypatch: pytest.MonkeyPatch, prefix: str) -> None:
    """Legacy google prefixes map onto pydantic-ai v2's `google` provider."""
    monkeypatch.setenv("GOOGLE_API_KEY", "test_key")
    model = infer_model(f"{prefix}:gemini-2.5-flash")
    assert isinstance(model, GoogleModel)
    assert model.model_name == "gemini-2.5-flash"


def test_provider_configs_accept_unlisted_identifiers() -> None:
    """Identifiers missing from the generated model names are still accepted."""
    assert OpenAIModelConfig(identifier="gpt-4o").identifier == "gpt-4o"
    assert OpenRouterModelConfig(identifier="openai/gpt-4o").identifier == "openai/gpt-4o"
    assert AnthropicModelConfig(identifier="claude-future-9").identifier == "claude-future-9"
    assert GeminiModelConfig(identifier="gemini-future-9").identifier == "gemini-future-9"


@pytest.mark.parametrize(
    ("env", "url", "title"),
    [
        ({}, "https://github.com/phil65/agentpool", "agentpool"),
        ({"TITLE": "mine"}, "https://github.com/phil65/agentpool", "mine"),
        ({"URL": "https://x.test", "TITLE": "mine"}, "https://x.test", "mine"),
        ({"URL": "https://x.test"}, "https://x.test", None),
    ],
)
def test_openrouter_gets_the_apps_name(
    env: dict[str, str], url: str, title: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test_key")
    for name in ("URL", "TITLE"):
        monkeypatch.delenv(f"OPENROUTER_APP_{name}", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(f"OPENROUTER_APP_{name}", value)
    config = OpenRouterModelConfig(identifier="openai/gpt-4o")
    for model in (infer_model("openrouter:openai/gpt-4o"), config.get_model()):
        headers = model.client.default_headers
        assert (headers.get("HTTP-Referer"), headers.get("X-Title")) == (url, title)


def test_nested_config_settings_reach_the_inner_models() -> None:
    from agentpool_config.model_configs import FallbackModelConfig, OpenAIModelConfig

    inner = OpenAIModelConfig(identifier="gpt-4o", temperature=0.1)
    fallback = FallbackModelConfig(models=[inner, "test"]).get_model()
    assert fallback.models[0].settings == {"temperature": 0.1}


def test_openai_compatible_config_chat() -> None:
    """An OpenAI-compatible service gets its own provider name and base URL, not OpenAI's key."""
    from pydantic_ai.models.openai import OpenAIChatModel

    config = OpenAICompatibleModelConfig(
        identifier="qwen/qwen3-coder",
        base_url="http://localhost:1234/v1",
        provider_name="lm-studio",
        extra_headers={"X-Title": "agentpool"},
        temperature=0.2,
    )
    model = config.get_model()
    assert isinstance(model, OpenAIChatModel)
    assert model.model_name == "qwen/qwen3-coder"
    assert model.system == "lm-studio"
    assert model.base_url == "http://localhost:1234/v1/"
    assert config.get_model_settings() == {
        "temperature": 0.2,
        "extra_headers": {"X-Title": "agentpool"},
    }


def test_openai_compatible_config_responses_and_key() -> None:
    from pydantic_ai.models.openai import OpenAIResponsesModel

    config = OpenAICompatibleModelConfig.model_validate({
        "type": "openai-compatible",
        "identifier": "kimi-k2",
        "base_url": "https://opencode.ai/zen/v1",
        "provider_name": "opencode-zen",
        "api_key": "secret",
        "api": "responses",
    })
    model = config.get_model()
    assert isinstance(model, OpenAIResponsesModel)
    assert model.client.api_key == "secret"
    assert "secret" not in repr(config)


def test_import_config_passes_non_string_kw_args() -> None:
    """`kw_args` takes any YAML value, not only strings."""
    from pydantic_ai.models.test import TestModel

    from agentpool_config.model_configs import ImportModelConfig

    config = ImportModelConfig.model_validate({
        "type": "import",
        "model": "pydantic_ai.models.test.TestModel",
        "kw_args": {"call_tools": [], "custom_output_text": "hi", "seed": 3},
    })
    model = config.get_model()
    assert isinstance(model, TestModel)
    assert (model.call_tools, model.custom_output_text, model.seed) == ([], "hi", 3)
