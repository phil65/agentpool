"""The model option names the provider when an agent has models of several (#90)."""

from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
from tokonomics.model_discovery.model_info import ModelInfo

from agentpool import Agent
from agentpool.agents.native_agent.config_options import NativeModelOption
from agentpool.agents.t3_agent.config_options import T3ModelOption


if TYPE_CHECKING:
    from agentpool.agents.modes import ModelOption


def _model(provider: str, name: str = "GPT-6") -> ModelInfo:
    return ModelInfo(id=f"{provider}/gpt-6", name=name, provider=provider)


@pytest.mark.parametrize(
    ("option", "models", "names"),
    [
        (
            NativeModelOption(),
            [_model("openai"), _model("openrouter"), _model("")],
            ["GPT-6 (openai)", "GPT-6 (openrouter)", "GPT-6"],
        ),
        (NativeModelOption(), [_model("openai"), _model("openai", "")], ["GPT-6", "openai/gpt-6"]),
        (
            T3ModelOption(),
            [_model("a", "A: GPT-6"), _model("b", "B: GPT-6")],
            ["A: GPT-6", "B: GPT-6"],
        ),
    ],
    ids=["several", "one", "named-already"],
)
async def test_models_are_named_with_their_provider(
    option: ModelOption[Any], models: list[ModelInfo], names: list[str]
) -> None:
    agent = Agent(name="a", model="test")
    agent.get_available_models = AsyncMock(return_value=models)  # type: ignore[method-assign]
    choices = await option.choices(agent)
    assert [c.name for c in choices] == names
    assert [c.value for c in choices] == [m.id for m in models]  # What is selected stays
