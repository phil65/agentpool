"""Configuration models for ACP (Agent Client Protocol) agents."""

from collections.abc import Sequence  # noqa: TC003
from typing import TYPE_CHECKING, Literal, assert_never

from pydantic import ConfigDict, Field
from schemez import Schema

from agentpool.models.fields import EnvVarsField  # noqa: TC001
from agentpool_config import AnyToolConfig, BaseToolConfig
from agentpool_config.nodes import BaseAgentConfig
from agentpool_config.toolsets import BaseToolsetConfig


if TYPE_CHECKING:
    from typing import Any

    from agentpool.agents.acp_agent import ACPAgent
    from agentpool.common_types import AnyEventHandlerType
    from agentpool.delegation import AgentPool
    from agentpool.resource_providers import ResourceProvider
    from agentpool.tools.base import Tool
    from agentpool.ui.base import InputProvider


class ACPConfigDefaults(Schema):
    """Default values of an ACP agent's session config options, by ACP v2 category.

    Each key is a category of ACP v2 config options (``SessionConfigOptionCategory``);
    the value is one of the values the agent offers for the option of that category
    (agent-defined, e.g. a model ID). They are applied to each session the node opens on
    the agent (new and resumed); a value a session's picker set wins over them.

    A category the agent offers no option for, or more than one, and a value it doesn't
    offer are skipped with a warning naming what the agent offers (use
    ``config_options`` to address an option by its ID).
    """

    model_config = ConfigDict(validate_by_name=True, validate_by_alias=True)

    mode: str | None = Field(default=None, title="Mode", examples=["code", "ask", "plan"])
    """Session mode (category ``mode``), e.g. a permission or behavior preset."""

    model: str | None = Field(
        default=None, title="Model", examples=["claude-sonnet-4.5", "gpt-5", "gemini-2.5-pro"]
    )
    """Model (category ``model``)."""

    model_options: str | None = Field(
        default=None, title="Model configuration", alias="model_config", examples=["1m"]
    )
    """Model configuration, e.g. a context window variant (category ``model_config``)."""

    speed: str | None = Field(default=None, title="Speed", examples=["fast", "standard"])
    """Output speed, e.g. a fast mode (category ``speed``)."""

    thought_level: str | None = Field(
        default=None, title="Thought level", examples=["low", "medium", "high"]
    )
    """Thinking / reasoning effort (category ``thought_level``)."""

    def by_category(self) -> dict[str, str]:
        """The values set, by ACP v2 category."""
        values = {
            "mode": self.mode,
            "model": self.model,
            "model_config": self.model_options,
            "speed": self.speed,
            "thought_level": self.thought_level,
        }
        return {category: value for category, value in values.items() if value is not None}


class BaseACPAgentConfig(BaseAgentConfig):
    """Base configuration for all ACP agents.

    Provides common fields and the interface for building commands.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "x-icon": "octicon:terminal-16",
            "x-doc-title": "ACP Agent Configuration",
        }
    )

    type: Literal["acp"] = Field("acp", init=False)
    """Top-level discriminator for agent type."""

    cwd: str | None = Field(
        default=None,
        title="Working Directory",
        examples=["/path/to/project", ".", "/home/user/myproject"],
    )
    """Working directory of the agent's process, and of sessions without one of their own."""

    env_vars: EnvVarsField = Field(default_factory=dict)
    """Environment variables to set (on top of the user's environment).

    The agent process gets the user's environment, a registry agent's own variables and
    these. Empty credential variables (``ANTHROPIC_API_KEY=``) are never passed: an agent
    would try the empty key instead of its login.
    """

    use_login: bool = Field(default=False, title="Use the agent's login")
    """Let the agent use its own login (subscription, OAuth) with its vendor.

    No API key (``*_API_KEY``, ``*_AUTH_TOKEN``, ...), provider endpoint override
    (``ANTHROPIC_BASE_URL``, ...) or provider switch (``CLAUDE_CODE_USE_BEDROCK``, ...) is
    passed to the agent process, also not from ``env_vars``. Login tokens such as
    ``CLAUDE_CODE_OAUTH_TOKEN`` are kept. Not used by remote agents.
    """

    drop_env_vars: list[str] = Field(
        default_factory=list,
        title="Dropped environment variables",
        examples=[["OPENAI_API_KEY", "HTTPS_PROXY"]],
    )
    """Environment variables never passed to the agent process (also not from ``env_vars``).

    Not used by remote agents.
    """

    tools: Sequence[AnyToolConfig | str] = Field(
        default_factory=list,
        title="Tools",
        examples=[
            [
                {"type": "subagent"},
                {"type": "agent_management"},
                "webbrowser:open",
            ],
        ],
    )
    """Tools and toolsets to expose to this ACP agent via MCP bridge.

    Supports both single tools and toolsets. These will be started as an
    in-process MCP server and made available to the external ACP agent.
    """

    auto_approve: bool = Field(default=False, title="Auto-approve permissions")
    """If True, automatically approve all permission requests from the remote agent."""

    defaults: ACPConfigDefaults = Field(
        default_factory=ACPConfigDefaults,
        title="Config option defaults",
        examples=[{"model": "claude-sonnet-4.5", "thought_level": "high", "mode": "code"}],
    )
    """Default values of the agent's session config options, by ACP v2 category.

    Applied to every session the node opens on the agent (new and resumed). A value
    set with a session's picker wins over them for that session.
    """

    config_options: dict[str, str | bool] = Field(
        default_factory=dict,
        title="Config options",
        examples=[{"_sandbox": "strict", "auto_approve": True}],
    )
    """Default values of the agent's session config options, by the agent's option ID.

    For options without a category, or when a category matches several options. Wins
    over ``defaults`` for the same option.
    """

    max_task_sessions: int = Field(default=8, ge=1, title="Max task sessions")
    """Most sessions of tasks (``task`` tool, workers, team members) kept open on the agent.

    Each task runs in an ACP session of its own, for which some agents keep a process
    running. Idle ones beyond this are closed, least recently used first, and resumed when
    their task is continued. Agents that can't close or resume sessions keep them all.
    """

    def get_command(self) -> str | None:
        """Get the command to spawn the ACP server.

        Returns None for registry-based agents (resolved at runtime).
        """
        return None

    def get_args(self) -> list[str]:
        """Get command arguments / extra args for registry agents."""
        return []

    def get_registry_id(self) -> str | None:
        """Get the ACP registry agent ID, if this is a registry-based agent."""
        return None

    def get_url(self) -> str | None:
        """Get the endpoint of a remote agent (None for agents run as a subprocess)."""
        return None

    def get_headers(self) -> dict[str, str]:
        """Get the HTTP headers for a remote agent."""
        return {}

    def get_tool_providers(self) -> list[ResourceProvider]:
        """Get all resource providers for this agent's tools."""
        from agentpool.resource_providers import StaticResourceProvider
        from agentpool.tools.base import FunctionTool

        providers: list[ResourceProvider] = []
        static_tools: list[Tool] = []

        for tool_config in self.tools:
            try:
                match tool_config:
                    case BaseToolsetConfig():
                        providers.append(tool_config.get_provider())
                    case str():
                        static_tools.append(FunctionTool.from_callable(tool_config))
                    case BaseToolConfig():
                        static_tools.append(tool_config.get_tool())
                    case _ as unreachable:
                        assert_never(unreachable)
            except Exception:  # noqa: BLE001
                continue

        if static_tools:
            providers.append(StaticResourceProvider(name="tools", tools=static_tools))

        return providers

    def get_agent[TDeps](
        self,
        event_handlers: Sequence[AnyEventHandlerType] | None = None,
        input_provider: InputProvider | None = None,
        pool: AgentPool[Any] | None = None,
        deps_type: type[TDeps] | None = None,  # type: ignore[valid-type]
    ) -> ACPAgent[TDeps]:
        from agentpool.agents.acp_agent import ACPAgent

        return ACPAgent[TDeps].from_config(
            self,
            event_handlers=event_handlers,
            input_provider=input_provider,
            agent_pool=pool,
            deps_type=deps_type,
        )


class ACPAgentConfig(BaseACPAgentConfig):
    """Configuration for a custom ACP agent with explicit command.

    Use this for ACP servers that don't have a preset, or when you need
    full control over the command and arguments.

    Example:
        ```yaml
        agents:
          custom_agent:
            type: acp
            provider: custom
            command: my-acp-server
            args: ["--mode", "coding"]
            cwd: /path/to/project
        ```
    """

    model_config = ConfigDict(json_schema_extra={"title": "Custom ACP Agent Configuration"})

    provider: Literal["custom"] = Field("custom", init=False)
    """Discriminator for custom ACP agent."""

    command: str = Field(
        ...,
        title="Command",
        examples=["claude-agent-acp", "aider", "my-custom-acp"],
    )
    """Command to spawn the ACP server."""

    args: list[str] = Field(
        default_factory=list,
        title="Arguments",
        examples=[["--mode", "coding"], ["--debug", "--verbose"]],
    )
    """Arguments to pass to the command."""

    def get_command(self) -> str:
        """Get the command to spawn the ACP server."""
        return self.command

    def get_args(self) -> list[str]:
        """Get command arguments."""
        return self.args


class RegistryACPAgentConfig(BaseACPAgentConfig):
    """Configuration for an ACP agent resolved from the ACP registry.

    The agent binary/package is automatically installed and launched based on
    the registry entry. Supports uvx, npx, and binary distributions.

    Example:
        ```yaml
        agents:
          coder:
            type: acp
            provider: registry
            registry_id: goose
            extra_args: ["--model", "gpt-4o"]
            cwd: /path/to/project

          gemini:
            type: acp
            provider: registry
            registry_id: gemini
            extra_args: ["--experimental-acp", "--model", "gemini-2.5-pro"]
        ```
    """

    model_config = ConfigDict(json_schema_extra={"title": "Registry ACP Agent Configuration"})

    provider: Literal["registry"] = Field("registry", init=False)
    """Discriminator for registry-based ACP agent."""

    registry_id: str = Field(
        ...,
        title="Registry Agent ID",
        examples=["goose", "gemini", "claude-acp", "opencode", "codex-acp", "stakpak"],
    )
    """Agent ID in the ACP registry (https://agentclientprotocol.com)."""

    extra_args: list[str] = Field(
        default_factory=list,
        title="Extra Arguments",
        examples=[
            ["--model", "gpt-4o"],
            ["--experimental-acp", "--yolo"],
        ],
    )
    """Extra CLI arguments appended after the registry-defined command."""

    def get_registry_id(self) -> str:
        """Get the ACP registry agent ID."""
        return self.registry_id

    def get_args(self) -> list[str]:
        """Get extra arguments for the registry agent."""
        return self.extra_args


class RemoteACPAgentConfig(BaseACPAgentConfig):
    """Configuration for a remote ACP agent (experimental).

    Uses the client side of ACP's Streamable HTTP & WebSocket transport RFD, compatible
    with the TypeScript SDK's experimental server: ``http(s)://`` URLs use Streamable
    HTTP, ``ws(s)://`` URLs WebSocket. Nothing is spawned locally.

    Example:
        ```yaml
        agents:
          contexter:
            type: acp
            provider: remote
            url: https://contexter.net/api/acp
            headers:
              X-API-Key: ${CONTEXTER_API_KEY}
        ```
    """

    model_config = ConfigDict(json_schema_extra={"title": "Remote ACP Agent Configuration"})

    provider: Literal["remote"] = Field("remote", init=False)
    """Discriminator for remote ACP agent."""

    url: str = Field(
        ...,
        title="Endpoint URL",
        examples=["https://example.com/api/acp", "wss://example.com/acp"],
        pattern=r"^(?i:https?|wss?)://",
    )
    """The agent's ``/acp`` endpoint (``http(s)://`` or ``ws(s)://``)."""

    headers: dict[str, str] = Field(
        default_factory=dict,
        title="HTTP Headers",
        examples=[{"X-API-Key": "${MY_API_KEY}"}, {"Authorization": "Bearer ${MY_TOKEN}"}],
    )
    """Headers sent with every request (e.g. authentication).

    ``${VAR}`` in values is replaced by the environment variable when the agent starts.
    """

    def get_url(self) -> str:
        """Get the remote endpoint."""
        return self.url

    def get_headers(self) -> dict[str, str]:
        """Get the HTTP headers, with ``${VAR}`` references resolved.

        Raises:
            ValueError: A header references an unset environment variable.
        """
        from agentpool.utils.env_refs import expand_env_refs

        return expand_env_refs(self.headers)
