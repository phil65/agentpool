"""The model configs offer every pydantic-ai model setting, with the same values.

When pydantic-ai adds, removes or changes a setting, these tests fail: update the config in
`agentpool_config/model_configs.py`.
"""

import enum
import types
import typing
from typing import Any, Literal

from pydantic_ai.models.anthropic import AnthropicModelSettings
from pydantic_ai.models.google import GoogleModelSettings
from pydantic_ai.models.openai import OpenAIResponsesModelSettings
from pydantic_ai.models.openrouter import OpenRouterModelSettings
from pydantic_ai.settings import ModelSettings
import pytest

from agentpool_config.model_configs import (
    GENERIC_SETTINGS,
    AnthropicModelConfig,
    BaseSettingsModelConfig,
    GeminiModelConfig,
    OpenAICompatibleModelConfig,
    OpenAIModelConfig,
    OpenRouterModelConfig,
    StringModelConfig,
)


CONFIGS: list[tuple[type[BaseSettingsModelConfig], type[Any]]] = [
    (StringModelConfig, ModelSettings),
    (OpenAICompatibleModelConfig, ModelSettings),
    (OpenAIModelConfig, OpenAIResponsesModelSettings),
    (AnthropicModelConfig, AnthropicModelSettings),
    (GeminiModelConfig, GoogleModelSettings),
    (OpenRouterModelConfig, OpenRouterModelSettings),
]

_SCALARS = (bool, int, float, str, types.NoneType)


def _settings_fields(config: type[BaseSettingsModelConfig]) -> dict[str, str]:
    """The config's settings fields by the settings key they are sent as."""
    return {
        config.settings_key(name): name
        for name in config.model_fields
        if name not in config.non_settings_fields
    }


def _simple_values(annotation: Any) -> frozenset[Any] | None:
    """The values a scalar/literal annotation allows, or None for structured types.

    A `str` in the annotation makes string literals redundant, so they are dropped.
    """
    if annotation in _SCALARS:
        return frozenset({annotation})
    origin = typing.get_origin(annotation)
    if origin is Literal:
        return frozenset(typing.get_args(annotation))
    if origin in (typing.Union, types.UnionType):
        parts = [_simple_values(arg) for arg in typing.get_args(annotation)]
        if any(part is None for part in parts):
            return None
        values = frozenset().union(*(p for p in parts if p is not None))
        if str in values:
            values = frozenset(v for v in values if not isinstance(v, str))
        return values
    if origin is list:
        (item,) = typing.get_args(annotation)
        inner = _simple_values(item)
        return None if inner is None else frozenset({("list", inner)})
    return None


def test_generic_settings_are_pydantic_ais() -> None:
    assert frozenset(typing.get_type_hints(ModelSettings)) == GENERIC_SETTINGS


@pytest.mark.parametrize(("config", "settings_type"), CONFIGS, ids=lambda c: c.__name__)
def test_config_offers_every_setting(
    config: type[BaseSettingsModelConfig], settings_type: type[Any]
) -> None:
    expected = set(typing.get_type_hints(settings_type))
    offered = set(_settings_fields(config))
    assert not expected - offered, f"settings missing from {config.__name__}"
    assert not offered - expected, f"{config.__name__} sends settings pydantic-ai doesn't know"


@pytest.mark.parametrize(("config", "settings_type"), CONFIGS, ids=lambda c: c.__name__)
def test_setting_values_match(
    config: type[BaseSettingsModelConfig], settings_type: type[Any]
) -> None:
    """Scalar and literal settings accept the same values as pydantic-ai's."""
    hints = typing.get_type_hints(settings_type)
    for key, field_name in _settings_fields(config).items():
        theirs = _simple_values(hints[key])
        if theirs is None:  # A structure (TypedDict, SDK type): passed through as a dict
            continue
        ours = _simple_values(config.model_fields[field_name].annotation)
        none = frozenset({types.NoneType})
        assert (ours or frozenset()) - none == theirs - none, f"{config.__name__}.{field_name}"


def test_settings_are_mapped_to_their_keys() -> None:
    config = OpenAIModelConfig(
        identifier="gpt-5",
        temperature=0.2,
        thinking="high",
        service_tier="flex",
        openai_service_tier="priority",
        reasoning_effort="max",
        native_tools=[{"type": "web_search"}],
    )
    assert config.get_model_settings() == {
        "temperature": 0.2,
        "thinking": "high",
        "service_tier": "flex",
        "openai_service_tier": "priority",
        "openai_reasoning_effort": "max",
        "openai_native_tools": [{"type": "web_search"}],
    }


def test_structured_settings_are_converted() -> None:
    from pydantic_ai.settings import ToolOrOutput

    config = AnthropicModelConfig.model_validate({
        "type": "anthropic",
        "identifier": "claude-sonnet-4-5",
        "tool_choice": {"function_tools": ["search"]},
        "cache": {"retention": "1h"},
        "anthropic_cache": "5m",
        "anthropic_thinking": {"type": "enabled", "budget_tokens": 2048},
        "effort": "high",
    })
    assert config.get_model_settings() == {
        "tool_choice": ToolOrOutput(function_tools=["search"]),
        "cache": {"retention": "1h"},
        "anthropic_cache": "5m",
        "anthropic_thinking": {"type": "enabled", "budget_tokens": 2048},
        "anthropic_effort": "high",
    }


def test_google_video_resolution_becomes_the_sdk_enum() -> None:
    from google.genai.types import MediaResolution

    config = GeminiModelConfig(
        identifier="gemini-2.5-flash", video_resolution="MEDIA_RESOLUTION_LOW"
    )
    settings = config.get_model_settings()
    assert settings == {"google_video_resolution": MediaResolution.MEDIA_RESOLUTION_LOW}
    assert isinstance(settings["google_video_resolution"], enum.Enum)


def test_model_fields_are_not_sent_as_settings() -> None:
    config = OpenAICompatibleModelConfig(
        identifier="qwen",
        base_url="http://localhost:1234/v1",
        provider_name="lm-studio",
        api_key="secret",
        api="responses",
    )
    assert config.get_model_settings() == {}
