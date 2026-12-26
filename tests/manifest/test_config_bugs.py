"""Model variants, jobs, conditions, fallback models, connections, file agents (#77)."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from pydantic import TypeAdapter
from pydantic_ai import ModelHTTPError, ModelRequest, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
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
    from collections.abc import AsyncIterator
    from pathlib import Path

    from pydantic_ai import ModelMessage


async def test_an_agent_uses_its_model_variant() -> None:
    """#77.1: an agent naming a model variant runs with the variant's model."""
    manifest = AgentsManifest.model_validate({
        "model_variants": {"fast_test": {"type": "test", "custom_output_text": "hi"}},
        "agents": {"a": {"model": "fast_test"}},
    })
    async with AgentPool(manifest) as pool:
        result = await pool.get_agent("a").run("hello")
    assert result.content == "hi"


VARIANTS = {
    "broken": {"type": "import", "model": "tests.manifest.test_config_bugs:_unavailable"},
    "hi": {"type": "test", "custom_output_text": "hi"},
}


async def _fail(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    raise ModelHTTPError(503, "broken")
    yield ""


_unavailable = FunctionModel(stream_function=_fail)


async def test_a_fallback_uses_model_variants() -> None:
    manifest = AgentsManifest.model_validate({
        "model_variants": {**VARIANTS, "safe": {"type": "fallback", "models": ["broken", "hi"]}},
        "agents": {
            "a": {"model": {"type": "fallback", "models": ["broken", "hi"]}},
            "b": {"model": "safe"},
            "c": {"model": "test"},
        },
    })
    async with AgentPool(manifest) as pool:
        await pool.get_agent("c").set_model("safe")
        for name in ("a", "b", "c"):
            assert (await pool.get_agent(name).run("hello")).content == "hi"


def test_a_fallback_can_have_the_name_of_its_first_model() -> None:
    variant = {"type": "fallback", "models": ["openai:gpt-5", "other"]}
    manifest = AgentsManifest.model_validate({
        "model_variants": {
            "openai:gpt-5": variant,
            "other": {"type": "fallback", "models": ["openai:gpt-5", "test"]},
        },
    })
    resolved = manifest.resolve_model("openai:gpt-5")
    assert resolved == FallbackModelConfig(
        models=[
            StringModelConfig(identifier="openai:gpt-5"),
            FallbackModelConfig(
                models=[
                    StringModelConfig(identifier="openai:gpt-5"),
                    StringModelConfig(identifier="test"),
                ]
            ),
        ]
    )


@pytest.mark.parametrize("nested", [False, True])
async def test_the_summary_of_a_compaction_uses_a_model_variant(nested: bool) -> None:
    step: dict[str, Any] = {"type": "summarize", "model": "hi", "threshold": 1, "keep_recent": 1}
    if nested:
        step = {"type": "when_count_exceeds", "threshold": 1, "step": step}
    manifest = AgentsManifest.model_validate({
        "model_variants": VARIANTS,
        "compaction": {"steps": [step]},
    })
    pipeline = manifest.get_compaction_pipeline()
    assert pipeline is not None
    prompt = ModelRequest(parts=[UserPromptPart("hello")])
    summary, last = await pipeline.apply([prompt, prompt])
    assert last is prompt
    [part] = summary.parts
    assert isinstance(part, UserPromptPart)
    assert part.content == "[Conversation Summary]\nhi"


def test_a_job_defaults_to_text_and_takes_imported_tools() -> None:
    """#77.2: no output type means str; tools given as import paths become tools."""
    job = Job(prompt="hello", tools=["builtins:print"])  # type: ignore[list-item]
    assert job.required_output_type is str
    assert Job(prompt="x", required_output_type="dict").required_output_type is dict  # type: ignore[arg-type]
    assert [tool.name for tool in job.get_tools()] == ["print"]


def test_manifest_loads_jobs_with_non_str_required_output_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#180: manifest jobs accept dict and custom model classes as required_output_type."""
    module_file = tmp_path / "job_types_test_mod.py"
    module_file.write_text(
        "from pydantic import BaseModel\nclass AuditReport(BaseModel):\n    ok: bool = True\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    manifest = AgentsManifest.from_yaml(
        """
        agents:
          docs: {type: native, model: {type: test}}
        jobs:
          dict_job:
            prompt: Return mapping
            required_output_type: dict
          model_job:
            prompt: Perform audit
            required_output_type: "job_types_test_mod:AuditReport"
        """
    )
    assert manifest.jobs["dict_job"].required_output_type is dict
    assert manifest.jobs["model_job"].required_output_type.__name__ == "AuditReport"


async def test_execute_job_uses_tools_knowledge_output_type_and_checks_requirements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#180: execute_job passes job tools, knowledge, output type, and validates requirements."""
    from unittest.mock import patch

    from pydantic_ai.models.function import FunctionModel

    from agentpool_cli.task import execute_job

    module_file = tmp_path / "job_exec_test_mod.py"
    module_file.write_text(
        "from pydantic import BaseModel\n"
        "class Report(BaseModel):\n"
        "    ok: bool = True\n"
        "class RequiredDeps:\n"
        "    pass\n"
        "def scan_repo(path: str) -> str:\n"
        '    """Scan a path."""\n'
        '    return "clean"\n'
    )
    notes = tmp_path / "notes.md"
    notes.write_text("Only inspect src/")
    monkeypatch.syspath_prepend(str(tmp_path))

    seen_tools: list[str] = []
    seen_prompts: list[str] = []

    async def stream(messages: list[Any], info: AgentInfo) -> Any:
        seen_tools.extend(t.name for t in info.function_tools)
        seen_prompts.extend(
            str(p.content) for m in messages for p in m.parts if hasattr(p, "content")
        )
        yield "done"

    orig_enter = AgentPool.__aenter__

    async def recording_enter(self: AgentPool[Any]) -> AgentPool[Any]:
        pool = await orig_enter(self)
        agent = pool.get_agent("docs")
        agent._model = FunctionModel(stream_function=stream)  # type: ignore[attr-defined]
        return pool

    manifest = AgentsManifest.from_yaml(
        f"""
        storage: {{title_generation_model: null, providers: [{{type: memory}}]}}
        agents:
          docs: {{type: native, model: {{type: test}}}}
        jobs:
          audit:
            prompt: Perform security audit
            tools: ["job_exec_test_mod:scan_repo"]
            knowledge:
              paths: ['{notes}']
          structured:
            prompt: Produce report
            required_output_type: "job_exec_test_mod:Report"
          needs_deps:
            prompt: Needs deps
            required_dependency: "job_exec_test_mod:RequiredDeps"
        """
    )

    with patch.object(AgentPool, "__aenter__", recording_enter):
        result = await execute_job("docs", "audit", manifest)
    assert result == "done"
    assert "scan_repo" in seen_tools
    assert any("Only inspect src/" in text for text in seen_prompts)

    # Structured output job returns an instance of Report
    structured_result = await execute_job("docs", "structured", manifest)
    assert type(structured_result).__name__ == "Report"

    # Unmet dependency requirement raises ValueError instead of silently running
    with pytest.raises(ValueError, match="does not meet requirements"):
        await execute_job("docs", "needs_deps", manifest)


_JOBS = """
storage: {title_generation_model: null, providers: [{type: memory}]}
agents:
  docs: {type: native, model: {type: test}}
  typed: {type: native, model: {type: test}, output_type: Report}
responses:
  Report: {response_schema: {type: inline, fields: {ok: {type: bool}}}}
jobs:
  untyped: {prompt: Go}
  text: {prompt: Go, required_output_type: str}
  mapping: {prompt: Go, required_output_type: dict}
  tools: {prompt: Go, tools: ["builtins:print"]}
"""


async def test_a_job_without_an_output_type_takes_the_agents() -> None:
    """Only a job that names a type changes the agent's."""
    from agentpool_cli.task import execute_job

    manifest = AgentsManifest.from_yaml(_JOBS)
    assert (await execute_job("typed", "untyped", manifest)).ok is False
    assert isinstance(await execute_job("typed", "text", manifest), str)


async def test_a_job_can_ask_for_a_builtin_type() -> None:
    from agentpool_cli.task import execute_job

    assert isinstance(await execute_job("docs", "mapping", AgentsManifest.from_yaml(_JOBS)), dict)


async def test_job_tools_an_agent_cannot_take_are_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """External agents only see tools of their session, some not even these."""
    from agentpool import Agent
    from agentpool.agents.capabilities import AgentCapabilities
    from agentpool_cli.task import execute_job

    monkeypatch.setattr(Agent, "capabilities", AgentCapabilities())
    with pytest.raises(ValueError, match="does not support the tools"):
        await execute_job("docs", "tools", AgentsManifest.from_yaml(_JOBS))


async def test_knowledge_paths_can_have_wildcards(tmp_path: Path) -> None:
    from agentpool.messaging import MessageHistory

    (tmp_path / "sub").mkdir()
    for name in ("b.md", "a.md", "sub/c.md", "d.txt"):
        (tmp_path / name).write_text(f"<{name}>")
    history = MessageHistory()
    await history.add_context_from_path(f"{tmp_path}/**/*.md")
    texts = [str(part) for part in history.get_pending_parts()]
    assert [text.split("<")[1].split(">")[0] for text in texts] == ["a.md", "b.md", "sub/c.md"]
    with pytest.raises(FileNotFoundError):
        await history.add_context_from_path(f"{tmp_path}/*.rst")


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
