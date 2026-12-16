"""pydantic-ai capabilities of native agents (`capabilities:` in pydantic-ai's spec format)."""

from dataclasses import dataclass
import json
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError
from pydantic_ai.capabilities import AbstractCapability, PrefixTools, Thinking, WebFetch
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.profiles import ModelProfile
import pytest

from agentpool import Agent, AgentPool
from agentpool.models.agents import NativeAgentConfig
from agentpool.models.manifest import AgentsManifest


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from pydantic_ai.messages import ModelMessage


@dataclass
class ReplyInPirate(AbstractCapability[Any]):
    """An own capability, loaded through `capability_types`."""

    accent: str = "Arr"

    def get_instructions(self) -> str:
        return f"Start every answer with {self.accent!r}."


CUSTOM_TYPES = {"ReplyInPirate": f"{__name__}:ReplyInPirate"}


def recording_model(seen: dict[str, Any]) -> FunctionModel:
    """A streaming model (with thinking support) recording what each request carries."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen["thinking"] = info.model_request_parameters.thinking
        seen["instructions"] = info.instructions
        yield "ok"

    return FunctionModel(stream_function=stream, profile=ModelProfile(supports_thinking=True))


def test_capabilities_from_yaml_in_spec_forms():
    manifest = AgentsManifest.from_yaml("""
agents:
  helper:
    type: native
    model: test
    capabilities:
      - WebFetch
      - Thinking: high
      - PrefixTools:
          capability: WebFetch
          prefix: web
""")
    config = manifest.agents["helper"]
    assert isinstance(config, NativeAgentConfig)
    web_fetch, thinking, prefixed = config.get_capabilities()
    assert isinstance(web_fetch, WebFetch)
    assert isinstance(thinking, Thinking)
    assert thinking.effort == "high"
    assert isinstance(prefixed, PrefixTools)
    assert prefixed.prefix == "web"
    assert isinstance(prefixed.wrapped, WebFetch)


def test_no_capabilities_by_default():
    assert NativeAgentConfig(model="test").get_capabilities() == []


def test_unknown_capability_fails_at_config_load():
    with pytest.raises(ValidationError, match=r"Unknown capability 'NoSuchCapability'.*Thinking"):
        AgentsManifest.from_yaml("""
agents:
  helper:
    type: native
    model: test
    capabilities:
      - NoSuchCapability
""")


def test_malformed_capability_entry_fails_at_config_load():
    with pytest.raises(ValidationError, match="Invalid capability entry"):
        NativeAgentConfig(model="test", capabilities=[{"Thinking": "high", "WebFetch": None}])


def test_wrong_arguments_fail_when_the_agent_is_created():
    config = NativeAgentConfig(
        name="helper", model="test", capabilities=[{"Thinking": {"no_such_option": 1}}]
    )
    with pytest.raises(ValueError, match=r"Agent 'helper': Failed to instantiate capability"):
        config.get_capabilities()


def test_own_capability_class_by_import_path():
    config = NativeAgentConfig(
        model="test",
        capabilities=[{"ReplyInPirate": {"accent": "Ahoy"}}],
        capability_types=CUSTOM_TYPES,
    )
    [capability] = config.get_capabilities()
    assert capability == ReplyInPirate(accent="Ahoy")


def test_own_capability_needs_its_type():
    with pytest.raises(ValidationError, match="Unknown capability 'ReplyInPirate'"):
        NativeAgentConfig(model="test", capabilities=["ReplyInPirate"])


async def test_configured_capabilities_take_effect_in_a_run():
    manifest = AgentsManifest.from_yaml(f"""
agents:
  helper:
    type: native
    model: test
    capabilities:
      - Thinking: high
      - ReplyInPirate
    capability_types:
      ReplyInPirate: {CUSTOM_TYPES["ReplyInPirate"]}
""")
    seen: dict[str, Any] = {}
    async with AgentPool(manifest) as pool:
        agent = pool.get_agent("helper")
        await agent.set_model(recording_model(seen))
        result = await agent.run("Hello")
    assert result.data == "ok"
    assert seen["thinking"] == "high"
    assert "Start every answer with 'Arr'." in seen["instructions"]


async def test_capabilities_passed_to_the_agent_directly():
    seen: dict[str, Any] = {}
    async with Agent(
        name="helper", model=recording_model(seen), capabilities=[Thinking("low")]
    ) as agent:
        await agent.run("Hello")
    assert seen["thinking"] == "low"


async def test_harness_capability_by_name(tmp_path):
    pytest.importorskip("pydantic_ai_harness")
    config = NativeAgentConfig(
        model="test",
        capabilities=[{"LocalWorkspace": str(tmp_path)}, "FileSystem"],
    )
    step = 0

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        nonlocal step
        step += 1
        if step == 1:
            args = json.dumps({"path": "note.txt", "content": "hello"})
            yield {0: DeltaToolCall(name="write_file", json_args=args, tool_call_id="call_1")}
        else:
            yield "written"

    async with Agent(
        name="helper",
        model=FunctionModel(stream_function=stream),
        capabilities=config.get_capabilities(),
    ) as agent:
        await agent.run("Write a note")
    assert (tmp_path / "note.txt").read_text() == "hello"
