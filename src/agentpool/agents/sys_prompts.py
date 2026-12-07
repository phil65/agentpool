"""System prompt management."""

from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from agentpool import log, text_templates
from agentpool.agents.exceptions import PromptResolutionError


if TYPE_CHECKING:
    from jinjarope import Environment

    from agentpool.agents.base_agent import BaseAgent
    from agentpool.common_types import SystemPromptInput
    from agentpool.delegation import AgentPool
    from agentpool.prompts.manager import PromptManager
    from agentpool_config.system_prompts import PromptConfig


ToolInjectionMode = Literal["off", "all"]
ToolUsageStyle = Literal["suggestive", "strict"]

logger = log.get_logger(__name__)


@cache
def get_jinja_env() -> Environment:
    from jinjarope import Environment

    return Environment()


def resolve_system_prompt_configs(
    system_prompt: str | Sequence[str | PromptConfig] | None,
    *,
    config_file_path: str | None = None,
    agent_pool: AgentPool[Any] | None = None,
    agent_name: str | None = None,
) -> list[str]:
    """Resolve config-level system prompt entries into plain strings."""
    if system_prompt is None:
        return []
    from agentpool_config.system_prompts import (
        FilePromptConfig,
        FunctionPromptConfig,
        LibraryPromptConfig,
        StaticPromptConfig,
    )

    prompts_to_process = [system_prompt] if isinstance(system_prompt, str) else system_prompt
    resolved: list[str] = []
    for prompt in prompts_to_process:
        match prompt:
            case (str() as text) | StaticPromptConfig(content=text):
                resolved.append(text)
            case FilePromptConfig(path=path, variables=variables):
                template_path = Path(path)
                if not template_path.is_absolute() and config_file_path:
                    template_path = Path(config_file_path).parent / path
                template_content = template_path.read_text("utf-8")
                if variables:
                    from jinjarope import Environment

                    env = Environment(undefined="silent", trim_blocks=False)
                    content = env.render_string(template_content, **variables)
                else:
                    content = template_content
                resolved.append(content)
            case LibraryPromptConfig(reference=reference):
                if agent_pool is None:
                    raise ValueError(f"Cannot resolve library prompt {reference!r}: no agent pool")
                try:
                    content = agent_pool.prompt_manager.get.sync(reference)
                    resolved.append(content)
                except Exception as e:
                    msg = f"Failed to load library prompt {reference!r} for {agent_name!r}"
                    logger.exception(msg)
                    raise ValueError(msg) from e
            case FunctionPromptConfig(function=function, arguments=arguments):
                resolved.append(function(**arguments))
    return resolved


async def _resolve_prompt(prompt: SystemPromptInput) -> str:
    if isinstance(prompt, str):
        return prompt
    result = prompt()
    return result if isinstance(result, str) else await result


class SystemPrompts:
    """Manages system prompts for an agent."""

    def __init__(
        self,
        prompts: SystemPromptInput | Sequence[SystemPromptInput] | None = None,
        template: str | None = None,
        dynamic: bool = True,
        prompt_manager: PromptManager | None = None,
        inject_agent_info: bool = True,
        inject_tools: ToolInjectionMode = "off",
        tool_usage_style: ToolUsageStyle = "suggestive",
    ) -> None:
        """Initialize prompt manager."""
        if prompts is None:
            self.prompts: list[SystemPromptInput] = []
        elif isinstance(prompts, Sequence) and not isinstance(prompts, str):
            self.prompts = list(prompts)
        else:
            self.prompts = [prompts]
        self.prompt_manager = prompt_manager
        self.template = template
        self.dynamic = dynamic
        self.inject_agent_info = inject_agent_info
        self.inject_tools = inject_tools
        self.tool_usage_style = tool_usage_style
        self._cached = False

    def __repr__(self) -> str:
        return (
            f"SystemPrompts(prompts={len(self.prompts)}, "
            f"dynamic={self.dynamic}, inject_agent_info={self.inject_agent_info}, "
            f"inject_tools={self.inject_tools!r})"
        )

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int | slice) -> SystemPromptInput | list[SystemPromptInput]:
        return self.prompts[idx]

    async def add_by_reference(self, reference: str) -> None:
        """Add a system prompt using reference syntax.

        Args:
            reference: [provider:]identifier[@version][?var1=val1,...]

        Examples:
            await sys_prompts.add_by_reference("code_review?language=python")
            await sys_prompts.add_by_reference("langfuse:expert@v2")
        """
        if not self.prompt_manager:
            raise PromptResolutionError("no prompt_manager available")

        try:
            content = await self.prompt_manager.get(reference)
            self.prompts.append(content)
        except Exception as e:
            raise PromptResolutionError(f"failed to add prompt {reference!r}") from e

    async def add(
        self,
        identifier: str,
        *,
        provider: str | None = None,
        version: str | None = None,
        variables: dict[str, Any] | None = None,
    ) -> None:
        """Add a system prompt.

        Args:
            identifier: Prompt identifier/name
            provider: Provider name (None = builtin)
            version: Optional version string
            variables: Optional template variables

        Examples:
            await sys_prompts.add("code_review", variables={"language": "python"})
            await sys_prompts.add("expert", provider="langfuse", version="v2")
        """
        if not self.prompt_manager:
            raise PromptResolutionError("no prompt_manager available")

        try:
            content = await self.prompt_manager.get_from(
                identifier,
                provider=provider,
                version=version,
                variables=variables,
            )
            self.prompts.append(content)
        except Exception as e:
            ref = f"{provider + ':' if provider else ''}{identifier}"
            raise PromptResolutionError(f"failed to add prompt {ref!r}") from e

    def clear(self) -> None:
        """Clear all system prompts."""
        self.prompts = []

    async def refresh_cache(self) -> None:
        """Force re-evaluation of prompts."""
        self.prompts = [await _resolve_prompt(prompt) for prompt in self.prompts]
        self._cached = True

    async def format_system_prompt(self, agent: BaseAgent[Any, Any]) -> str:
        """Format complete system prompt."""
        if not self.dynamic and not self._cached:
            await self.refresh_cache()
        resolved = (
            [await _resolve_prompt(p) for p in self.prompts] if self.dynamic else self.prompts
        )
        tools = await agent.tools.get_tools("enabled") if self.inject_tools != "off" else []
        env = get_jinja_env()
        template = env.from_string(self.template or text_templates.get_system_prompt())
        result = template.render(
            agent=agent,
            tools=tools,
            prompts=resolved,
            dynamic=self.dynamic,
            inject_agent_info=self.inject_agent_info,
            inject_tools=self.inject_tools,
            tool_usage_style=self.tool_usage_style,
        )
        return result.strip()
