"""Model variants, jobs, conditions, fallback models, connections, file agents (#77)."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from pydantic import TypeAdapter
import pytest

from agentpool import AgentPool, AgentsManifest
from agentpool.messaging import ChatMessage
from agentpool.models.file_agents import ClaudeFileAgentConfig
from agentpool.models.file_parsing import parse_agent_file, parse_file_agent_reference
from agentpool_config.conditions import AndCondition, Condition, CostCondition, Jinja2Condition
from agentpool_config.event_handlers import StdoutEventHandlerConfig, resolve_handler_configs
from agentpool_config.events import ConnectionContentCondition
from agentpool_config.forward_targets import FileConnectionConfig
from agentpool_config.model_configs import (
    AnyModelConfig,
    FallbackModelConfig,
    OpenAIModelConfig,
    StringModelConfig,
)
from agentpool_config.task import Job


if TYPE_CHECKING:
    from pathlib import Path


async def test_an_agent_uses_its_model_variant() -> None:
    """#77.1: an agent naming a model variant runs with the variant's model."""
    manifest = AgentsManifest.model_validate({
        "model_variants": {"fast_test": {"type": "test", "custom_output_text": "hi"}},
        "agents": {"a": {"model": "fast_test"}},
    })
    async with AgentPool(manifest) as pool:
        result = await pool.get_agent("a").run("hello")
    assert result.content == "hi"


def test_a_job_defaults_to_text_and_takes_imported_tools() -> None:
    """#77.2: no output type means str; tools given as import paths become tools."""
    job = Job(prompt="hello", tools=["builtins:print"])  # type: ignore[list-item]
    assert job.required_output_type is str
    assert Job(prompt="x", required_output_type="dict").required_output_type is dict  # type: ignore[arg-type]
    assert [tool.name for tool in job.get_tools()] == ["print"]


@pytest.mark.parametrize(
    ("template", "expected"), [("{{ 1 > 10 }}", False), ("{{ 1 < 10 }}", True)]
)
async def test_a_jinja_condition_is_its_rendered_boolean(template: str, expected: bool) -> None:
    """#77.3: a template rendering "False" doesn't pass."""
    context: Any = None
    assert await Jinja2Condition(template=template).check(context) is expected


def test_combined_and_cost_conditions_validate() -> None:
    """#77.4: and/or hold any condition; ``cost`` is a condition type."""
    adapter: TypeAdapter[Any] = TypeAdapter(Condition)
    combined = adapter.validate_python({
        "type": "or",
        "conditions": [{"type": "and", "conditions": [{"type": "word_match", "words": ["x"]}]}],
    })
    assert isinstance(combined.conditions[0], AndCondition)
    assert isinstance(adapter.validate_python({"type": "cost", "max_cost": 1.0}), CostCondition)


def test_fallback_models_take_model_configs() -> None:
    """#77.5: a fallback's models may be configs with settings, not only ids."""
    adapter: TypeAdapter[Any] = TypeAdapter(AnyModelConfig)
    config = adapter.validate_python({
        "type": "fallback",
        "models": [{"type": "openai", "identifier": "gpt-5", "temperature": 0.5}, "test"],
    })
    assert isinstance(config, FallbackModelConfig)
    first = config.models[0]
    assert isinstance(first, OpenAIModelConfig)
    assert first.temperature == 0.5


async def test_a_file_connection_appends_formatted_messages(tmp_path: Path) -> None:
    """#77.6: the default template renders, each message is appended, {agent} resolves."""
    from agentpool import Agent

    source = Agent(name="src", model="test")
    node = FileConnectionConfig(path=str(tmp_path / "logs" / "{agent}.log")).get_node([], source)
    await node.run("hello")
    await node.run("again")
    lines = (tmp_path / "logs" / "src.log").read_text().splitlines()
    assert [line.split("] ", 1)[1] for line in lines] == ["src: hello", "src: again"]


@pytest.mark.parametrize("frontmatter", ["model: inherit\n", ""])
def test_file_agents_inheriting_their_model_use_the_entrys(
    tmp_path: Path, frontmatter: str
) -> None:
    """#77.7: ``model: inherit`` (or none) takes the file_agents entry's model."""
    path = tmp_path / "reviewer.md"
    path.write_text(f"---\nname: reviewer\ndescription: Reviews\n{frontmatter}---\nReview.\n")
    reference = ClaudeFileAgentConfig(path=str(path), model="test")
    config = parse_file_agent_reference(reference)
    assert isinstance(config.model, StringModelConfig)
    assert config.model.identifier == "test"
    with pytest.raises(ValueError, match="set `model`"):
        parse_agent_file(str(path), file_format="claude")


async def test_content_conditions_with_mode_all_need_every_word() -> None:
    """#77.8: ``mode: all`` requires all words."""
    message = ChatMessage(content="hello world", role="assistant")
    event: Any = SimpleNamespace(message=message)
    words = ["hello", "MISSING"]
    assert not await ConnectionContentCondition(words=words, mode="all").check(event)
    assert await ConnectionContentCondition(words=words, mode="any").check(event)


def test_disabled_event_handlers_are_left_out() -> None:
    """#77.9: ``enabled: false`` turns a handler off."""
    assert resolve_handler_configs([StdoutEventHandlerConfig(enabled=False)]) == []
    assert len(resolve_handler_configs([StdoutEventHandlerConfig()])) == 1
