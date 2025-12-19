"""Pool server configuration."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Literal, assert_never

from evented.configs import EventConfig
from pydantic import ConfigDict, Field, SecretStr
from schemez import Schema


TransportType = Literal["stdio", "sse", "streamable-http"]


class BasePoolServerConfig(Schema):
    """Base configuration for pool servers."""

    type: str = Field(title="Server type")
    """Type discriminator for server configurations."""

    enabled: bool = Field(default=False, title="Server enabled")
    """Whether this server is currently enabled."""


class MCPPoolServerConfig(BasePoolServerConfig):
    """Configuration for pool-based MCP server."""

    type: Literal["mcp"] = Field("mcp", init=False)
    """MCP server type."""

    # Resource exposure control
    serve_nodes: list[str] | bool = Field(
        default=True,
        title="Serve nodes",
        examples=[["node1", "node2"], ["analysis", "transform"]],
    )
    """Which nodes to expose as tools:
    - True: All nodes
    - False: No nodes
    - list[str]: Specific node names
    """

    serve_prompts: list[str] | bool = Field(
        default=True,
        title="Serve prompts",
        examples=[["prompt1", "prompt2"], ["system", "user"]],
    )
    """Which prompts to expose:
    - True: All prompts from manifest
    - False: No prompts
    - list[str]: Specific prompt names
    """

    transport: TransportType = Field(
        default="stdio",
        title="Transport type",
        examples=["stdio", "sse", "streamable-http"],
    )
    """Transport type to use."""

    host: str = Field(
        default="localhost",
        title="Server host",
        examples=["localhost", "0.0.0.0", "127.0.0.1"],
    )
    """Host to bind server to (SSE / Streamable-HTTP only)."""

    port: int = Field(
        default=3001,
        gt=0,
        title="Server port",
        examples=[3001, 8080, 9000],
    )
    """Port to listen on (SSE / Streamable-HTTP only)."""

    cors_origins: list[str] = Field(
        default_factory=lambda: ["*"],
        title="CORS origins",
        examples=[["*"], ["https://example.com", "https://app.com"]],
    )
    """Allowed CORS origins (SSE / Streamable-HTTP only)."""

    zed_mode: bool = Field(default=False, title="Zed editor mode")
    """Enable Zed editor compatibility mode."""

    model_config = ConfigDict(frozen=True)

    def should_serve_node(self, name: str) -> bool:
        """Check if a node should be exposed."""
        match self.serve_nodes:
            case True:
                return True
            case False:
                return False
            case list():
                return name in self.serve_nodes
            case _ as unreachable:
                assert_never(unreachable)

    def should_serve_prompt(self, name: str) -> bool:
        """Check if a prompt should be exposed."""
        match self.serve_prompts:
            case True:
                return True
            case False:
                return False
            case list():
                return name in self.serve_prompts
            case _ as unreachable:
                assert_never(unreachable)


class A2APoolServerConfig(BasePoolServerConfig):
    """Configuration for A2A (Agent-to-Agent) server."""

    type: Literal["a2a"] = Field("a2a", init=False)
    """A2A server type."""

    host: str = Field(
        default="localhost",
        title="Server host",
        examples=["localhost", "0.0.0.0", "127.0.0.1"],
    )
    """Host to bind server to."""

    port: int = Field(
        default=8001,
        gt=0,
        title="Server port",
        examples=[8001, 8080, 9000],
    )
    """Port to listen on."""

    raise_exceptions: bool = Field(
        default=False,
        title="Raise exceptions",
    )
    """Whether to raise exceptions during server start."""

    cors_origins: list[str] = Field(
        default_factory=lambda: ["*"],
        title="CORS origins",
        examples=[["*"], ["https://example.com", "https://app.com"]],
    )
    """Allowed CORS origins."""

    serve_docs: bool = Field(default=True, title="Serve documentation")
    """Whether to serve API documentation endpoints."""


class ACPPoolServerConfig(BasePoolServerConfig):
    """Configuration for ACP (Agent Client Protocol) server."""

    type: Literal["acp"] = Field("acp", init=False)
    """ACP server type."""

    file_access: bool = Field(
        default=True,
        title="File access",
    )
    """Whether to allow file system access."""

    terminal_access: bool = Field(
        default=True,
        title="Terminal access",
    )
    """Whether to allow terminal/shell access."""

    raise_exceptions: bool = Field(
        default=False,
        title="Raise exceptions",
    )
    """Whether to raise exceptions during server start."""


class AGUIPoolServerConfig(BasePoolServerConfig):
    """Configuration for AGUI (AG-UI) server."""

    type: Literal["agui"] = Field("agui", init=False)
    """AGUI server type."""

    host: str = Field(
        default="localhost",
        title="Server host",
        examples=["localhost", "0.0.0.0", "127.0.0.1"],
    )
    """Host to bind server to."""

    port: int = Field(
        default=8002,
        gt=0,
        title="Server port",
        examples=[8002, 8080, 9000],
    )
    """Port to listen on."""

    raise_exceptions: bool = Field(
        default=False,
        title="Raise exceptions",
    )
    """Whether to raise exceptions during server start."""

    cors_origins: list[str] = Field(
        default_factory=lambda: ["*"],
        title="CORS origins",
        examples=[["*"], ["https://example.com", "https://app.com"]],
    )
    """Allowed CORS origins."""

    serve_docs: bool = Field(default=True, title="Serve documentation")
    """Whether to serve API documentation endpoints."""


class OpenAIAPIPoolServerConfig(BasePoolServerConfig):
    """Configuration for OpenAI-compatible API server."""

    type: Literal["openai-api"] = Field("openai-api", init=False)
    """OpenAI API server type."""

    host: str = Field(
        default="0.0.0.0",
        title="Server host",
        examples=["localhost", "0.0.0.0", "127.0.0.1"],
    )
    """Host to bind server to."""

    port: int = Field(
        default=8000,
        gt=0,
        title="Server port",
        examples=[8000, 8080, 9000],
    )
    """Port to listen on."""

    cors: bool = Field(default=True, title="Enable CORS")
    """Whether to enable CORS middleware."""

    docs: bool = Field(default=True, title="Enable API docs")
    """Whether to enable API documentation endpoints."""

    api_key: SecretStr | None = Field(
        default=None,
        title="API key",
    )
    """Optional API key for authentication."""

    raise_exceptions: bool = Field(
        default=False,
        title="Raise exceptions",
    )
    """Whether to raise exceptions during server start."""

    cors_origins: list[str] = Field(
        default_factory=lambda: ["*"],
        title="CORS origins",
        examples=[["*"], ["https://example.com", "https://app.com"]],
    )
    """Allowed CORS origins."""


class EventRoute(Schema):
    """Maps event sources to a target node."""

    node: str = Field(
        title="Target node",
        examples=["code-reviewer", "summary-team", "dispatcher"],
    )
    """Name of the node that receives events from these sources."""

    sources: Sequence[EventConfig] = Field(
        title="Event sources",
        examples=[
            [{"type": "file", "paths": ["./src"]}],
            [{"type": "time", "schedule": "0 9 * * *", "prompt": "Daily report"}],
        ],
    )
    """Event sources that trigger this node."""


class EventPoolServerConfig(BasePoolServerConfig):
    """Configuration for event-driven server.

    Receives events from various sources (file watchers, webhooks, cron, email)
    and dispatches them to nodes in the pool.

    Example:
        ```yaml
        servers:
          events:
            type: events
            enabled: true
            routing:
              - node: code-reviewer
                sources:
                  - type: file
                    paths: ["./src/**/*.py"]
              - node: summary-team
                sources:
                  - type: time
                    schedule: "0 9 * * *"
                    prompt: "Generate daily summary"
        ```
    """

    type: Literal["events"] = Field("events", init=False)
    """Event server type."""

    routing: Sequence[EventRoute] = Field(
        default_factory=list,
        title="Event routing",
        examples=[
            [
                {"node": "code-reviewer", "sources": [{"type": "file", "paths": ["./src"]}]},
                {
                    "node": "reporter",
                    "sources": [{"type": "time", "schedule": "0 9 * * *", "prompt": "Report"}],
                },
            ],
        ],
    )
    """Routes mapping event sources to target nodes."""

    raise_exceptions: bool = Field(
        default=False,
        title="Raise exceptions",
    )
    """Whether to raise exceptions during server start."""


PoolServerConfig = Annotated[
    MCPPoolServerConfig
    | A2APoolServerConfig
    | ACPPoolServerConfig
    | AGUIPoolServerConfig
    | OpenAIAPIPoolServerConfig
    | EventPoolServerConfig,
    Field(discriminator="type"),
]
