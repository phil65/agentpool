"""Tests for infer_model function."""

import pytest

from agentpool.llm import infer_model


def test_openai_model():
    """Test creating an OpenAI model."""
    model = infer_model("openai:gpt-3.5-turbo")
    assert model.model_name == "gpt-3.5-turbo"
    # assert model.system == "openai"


def test_openrouter_format():
    """Test openrouter format conversion."""
    model = infer_model("openrouter:anthropic/claude-3-sonnet-20240229")
    # Check that colon was converted to slash in model name
    assert "claude-3-sonnet-20240229" in model.model_name
    assert "/" in model.model_name
    # assert model.system == "openrouter"


def test_import_model():
    """Test importing a model."""
    model = infer_model("import:pydantic_ai.models.test:TestModel")
    assert model.__class__.__name__ == "TestModel"


def test_pydantic_ai_providers_are_used(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prefixes pydantic-ai knows resolve to its own models."""
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY", "test_key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test_key")
    assert infer_model("github-copilot:gpt-5").system == "github-copilot"
    assert infer_model("deepseek:deepseek-chat").system == "deepseek"


@pytest.mark.parametrize(
    ("model", "replacement"),
    [
        ("grok:grok-4", "xai:"),
        ("copilot:gpt-4o", "github-copilot:"),
        ("zen:kimi-k2", "openai-compatible"),
        ("perplexity:sonar", "openai-compatible"),
        ("lm-studio:qwen", "openai-compatible"),
        ("input", "no replacement"),
        ("remote_model:ws://host/v1", "no replacement"),
        ("remote_input:ws://host/v1", "no replacement"),
    ],
)
def test_removed_prefixes_name_their_replacement(model: str, replacement: str) -> None:
    """A prefix that is no longer resolved fails naming what to use instead."""
    with pytest.raises(ValueError, match="was removed") as exc_info:
        infer_model(model)
    assert replacement in str(exc_info.value)


def test_removed_prefix_in_fallback_chain() -> None:
    with pytest.raises(ValueError, match="'grok' was removed"):
        infer_model("test,grok:grok-4")
