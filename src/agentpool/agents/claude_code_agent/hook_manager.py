"""Hook manager for ClaudeCodeAgent.

Centralizes all hook-related logic:
- Built-in hooks (injection via PostToolUse)
- AgentHooks integration
- Injection consumption from PromptInjectionManager
"""

import re
from typing import TYPE_CHECKING

from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from clawd_code_sdk.models import (
        HookContext,
        HookEvent,
        HookInput,
        HookMatcher,
        SyncHookJSONOutput,
    )
    from exxec import ExecutionEnvironment

    from agentpool.agents.prompt_injection import PromptInjectionManager
    from agentpool.hooks import AgentHooks

logger = get_logger(__name__)


class ClaudeCodeHookManager:
    """Manages SDK hooks for ClaudeCodeAgent.

    Responsibilities:
    - Builds SDK hooks configuration from multiple sources
    - Consumes injections from PromptInjectionManager
    - Provides clean API for hook-related operations
    """

    def __init__(
        self,
        *,
        agent_name: str,
        agent_hooks: AgentHooks,
        injections: Callable[[], PromptInjectionManager] | None = None,
        set_mode: Callable[[str, str], Awaitable[None]] | None = None,
        env: ExecutionEnvironment | None = None,
        allowed_mcp_tools: Mapping[str, frozenset[str]] | None = None,
    ) -> None:
        """Initialize hook manager.

        Args:
            agent_name: Name of the agent (for logging/events)
            agent_hooks: Optional AgentHooks for pre/post tool hooks
            injections: The injection manager of the turn running, looked up at each
                tool call (the SDK runs hooks outside the turn's context)
            set_mode: Callback to set agent mode (mode_id, category_id)
            env: Agent's execution environment, passed to command hooks
            allowed_mcp_tools: The only tools allowed of some MCP servers, by the prefix of
                the server's tools (see ``McpToolFilters``)
        """
        self.agent_name = agent_name
        self.agent_hooks = agent_hooks
        self._injections = injections
        self._set_mode = set_mode
        self._env = env
        self._allowed_mcp_tools = allowed_mcp_tools or {}

    def build_hooks(self) -> dict[HookEvent, list[HookMatcher]]:
        """Build complete SDK hooks configuration.

        Combines:
        - Built-in hooks (injection via PostToolUse)
        - AgentHooks (pre/post tool use)

        Returns:
            Dictionary mapping hook event names to HookMatcher lists
        """
        from clawd_code_sdk.models import HookMatcher

        from agentpool.agents.claude_code_agent.converters import build_sdk_hooks_from_agent_hooks

        result: dict[HookEvent, list[HookMatcher]] = {}
        # Add PostToolUse hook for injection
        result["PostToolUse"] = [HookMatcher(matcher="*", hooks=[self._on_post_tool_use])]
        if self._allowed_mcp_tools:
            servers = "|".join(f"{re.escape(prefix)}.*" for prefix in self._allowed_mcp_tools)
            matcher = HookMatcher(matcher=servers, hooks=[self._on_filtered_mcp_tool])
            result["PreToolUse"] = [matcher]
        # Merge AgentHooks if present
        agent_hooks = build_sdk_hooks_from_agent_hooks(self.agent_hooks, self.agent_name, self._env)
        for event_name, matchers in agent_hooks.items():
            if event_name in result:
                result[event_name].extend(matchers)
            else:
                result[event_name] = matchers

        return result

    async def _on_filtered_mcp_tool(
        self,
        input_data: HookInput,
        tool_use_id: str | None,
        context: HookContext,
    ) -> SyncHookJSONOutput:
        """Deny the tools an MCP server's ``enabled_tools`` leaves out."""
        tool = str(input_data.get("tool_name", ""))
        for prefix, allowed in self._allowed_mcp_tools.items():
            if tool.startswith(prefix) and tool not in allowed:
                return {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": f"The tool {tool} is not enabled.",
                    }
                }
        return {}

    async def _on_post_tool_use(
        self,
        input_data: HookInput,
        tool_use_id: str | None,
        context: HookContext,
    ) -> SyncHookJSONOutput:
        """Handle PostToolUse hook for injection and observation.

        Consumes pending injection from the shared PromptInjectionManager
        and adds it as additionalContext in the response.
        """
        from clawd_code_sdk.models import PostToolUseHookSpecificOutput

        result: SyncHookJSONOutput = {"continue_": True}
        # Consume pending injection from shared manager
        tool_name = input_data.get("tool_name", "unknown")
        if self._injections is not None and (injection := await self._injections().consume()):
            logger.debug("Injecting context after tool use", agent=self.agent_name, tool=tool_name)
            result["hookSpecificOutput"] = PostToolUseHookSpecificOutput(
                hookEventName="PostToolUse",
                additionalContext=injection,
            )
        if tool_name == "EnterPlanMode" and self._set_mode:
            await self._set_mode("plan", "mode")

        return result
