import pytest
import yaml

from agentpool import AgentsManifest
from agentpool.prompts.manager import PromptManager


TEST_CONFIG = """
prompts:
  system_prompts:
    simple_prompt:
      content: "This is a simple prompt"
      category: role

    template_prompt:
      content: "Hello {{ name }}, welcome to {{ place }}!"
      category: role

    complex_prompt:
      content: "You are a {{ role }} specialized in {{ domain }}."
      category: methodology

agents: {}  # Empty but required
"""


async def test_builtin_provider():
    # Load test config
    config = yaml.safe_load(TEST_CONFIG)
    manifest = AgentsManifest.model_validate(config)
    prompt_manager = PromptManager(manifest.prompts)

    # Test simple prompt
    result = await prompt_manager.get("simple_prompt")
    assert result == "This is a simple prompt"

    # Test prompt with variables
    result = await prompt_manager.get("template_prompt?name=Alice,place=Wonderland")
    assert result == "Hello Alice, welcome to Wonderland!"

    # Test non-existent prompt
    with pytest.raises(RuntimeError, match="Failed to get prompt"):
        await prompt_manager.get("non_existent_prompt")

    # Test invalid variable reference
    with pytest.raises(RuntimeError, match="Failed to get prompt"):
        await prompt_manager.get("template_prompt?invalid=value")

    # Test prompt without required variables
    with pytest.raises(RuntimeError, match="Failed to get prompt"):
        await prompt_manager.get("template_prompt")

    # Test listing prompts
    prompts = await prompt_manager.list_prompts("builtin")
    assert "builtin" in prompts
    assert set(prompts["builtin"]) == {
        "simple_prompt",
        "template_prompt",
        "complex_prompt",
    }

    # Test listing non-existent provider
    with pytest.raises(KeyError):
        await prompt_manager.list_prompts("non_existent")

    # Test default provider
    result = await prompt_manager.get("simple_prompt")  # no provider prefix
    assert result == "This is a simple prompt"


if __name__ == "__main__":
    pytest.main([__file__, "-vv"])


def test_a_reference_with_version_and_variables() -> None:
    """#76.3: the query after a version is variables, not part of the version."""
    from agentpool.prompts.manager import parse_prompt_reference

    assert parse_prompt_reference("langfuse:code_review@v2?style=detailed") == (
        "langfuse",
        "code_review",
        "v2",
        {"style": "detailed"},
    )


async def test_a_prompt_command_passes_all_its_arguments() -> None:
    """#76.3: a slash command with several keyword arguments renders with all of them."""
    from slashed import CommandContext, CommandStore

    from agentpool.agents.staged_content import StagedContent

    manifest = AgentsManifest.model_validate(yaml.safe_load(TEST_CONFIG))
    prompt_manager = PromptManager(manifest.prompts)
    staged = StagedContent()
    store = CommandStore()
    store.register_command(
        prompt_manager.create_prompt_hub_command("builtin", "template_prompt", staged)
    )
    printed: list[str] = []

    class Output:
        async def print(self, message: str) -> None:
            printed.append(message)

    ctx = CommandContext(output=Output(), data=None, command_store=store)
    await store.execute_command("template_prompt --name Alice --place Wonderland", ctx)

    assert "Hello Alice, welcome to Wonderland!" in (await staged.consume_as_text() or "")


async def test_prompt_manager_registers_fabric_and_braintrust_hubs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fabric and Braintrust prompt hubs register cleanly and forward version/variables."""
    from types import SimpleNamespace
    from typing import Any

    from pydantic import SecretStr

    from agentpool_config.prompt_hubs import BraintrustConfig, FabricConfig
    from agentpool_config.system_prompts import PromptLibraryConfig
    from agentpool_prompts import braintrust_hub

    seen: list[dict[str, Any]] = []

    def fake_load_prompt(**kwargs: Any) -> Any:
        seen.append(kwargs)
        block = SimpleNamespace(
            type="completion",
            content="Review {{ lang }} code",
        )
        return SimpleNamespace(prompt=block)

    monkeypatch.setattr(braintrust_hub, "init_logger", lambda **kwargs: None)
    monkeypatch.setattr(braintrust_hub, "load_prompt", fake_load_prompt)

    config = PromptLibraryConfig(
        providers=[
            FabricConfig(),
            BraintrustConfig(api_key=SecretStr("x"), project="p"),
        ]
    )
    manager = PromptManager(config)
    assert "fabric" in manager.providers
    assert "braintrust" in manager.providers

    rendered = await manager.get("braintrust:review@2?lang=python")
    assert rendered == "Review python code"
    assert seen == [{"slug": "review", "version": "2", "project": "p"}]
