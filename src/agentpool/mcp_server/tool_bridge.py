"""MCP server bridge for exposing ToolManager tools to ACP agents.

This module provides a bridge that exposes a ToolManager's tools as an MCP server
using HTTP transport. This allows ACP agents (external agents like Claude Code,
Gemini CLI, etc.) to use our internal toolsets like SubagentTools,
AgentManagementTools, etc.

The bridge runs in-process on the same event loop, providing direct access to
the pool and avoiding IPC serialization overhead.

One bridge serves every session of its agent. Each session reaches it through its own
route (:meth:`ToolManagerBridge.url_for`, or ``find_route`` for a backend that shares one
connection between its sessions): a tool call runs with the context of the turn
running on its route, so turns of different sessions on one agent don't share their
input provider, deps or injections.

The bridge listens on localhost, where any local process could reach it: it serves only
requests carrying its random bearer token (:attr:`ToolManagerBridge.headers`), which the
backends get in the MCP server config they are handed.
"""

import asyncio
from collections import deque
from contextlib import asynccontextmanager, nullcontext, suppress
from contextvars import Context as ContextVars
from dataclasses import dataclass, field, replace
import inspect
import json
import secrets
import socket
import time
from typing import TYPE_CHECKING, Any, Self, cast, get_type_hints
from urllib.parse import quote
from uuid import uuid4
from weakref import WeakSet

import anyio
from pydantic_ai import RunContext, RunUsage
from pydantic_ai.models.test import TestModel

from agentpool.agents import Agent
from agentpool.agents.runtime import activate
from agentpool.log import get_logger
from agentpool.sessions.environment import (
    SessionEnvironment,
    current_session_environment,
    use_session_environment,
    without_session_environment,
)
from agentpool.utils.network import BearerAuth, wait_until_started
from agentpool.utils.signatures import (
    annotation_names,
    create_modified_signature,
    filter_schema_params,
    get_forwardref_signature,
    get_params_matching_predicate,
    update_signature,
)


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Mapping, Sequence

    from fastmcp import Context, FastMCP
    from fastmcp.tools import Tool as FastMCPTool, ToolResult as FastMCPToolResult
    from mcp.server.connection import Connection
    from pydantic_ai import UserContent
    from uvicorn import Server

    from agentpool.agents import AgentContext
    from agentpool.agents.base_agent import BaseAgent
    from agentpool.resource_providers import ResourceChangeEvent
    from agentpool.tools.base import Tool


logger = get_logger(__name__)

DEFAULT_ROUTE = ""
"""The route of the agent's default session: the bridge's plain URL."""

ROUTE_PARAM = "route"
"""Query parameter of the bridge URL naming the route (see ``url_for``)."""

_SAME_ARGS_WAIT_SECONDS = 0.5
"""How long a bridge tool call waits for a ToolCallStartEvent with its own arguments."""

_TOOL_START_WAIT_SECONDS = 5.0
"""How long it then waits for any ToolCallStartEvent of its tool.

The events arrive as fast as the turn's consumer (a client over the network) takes them.
"""


def _names_tool(announced: str, tool_name: str) -> bool:
    """Whether a backend's name for a tool call means ``tool_name``, maybe with its server."""
    return announced == tool_name or announced.endswith(
        tuple(f"{separator}{tool_name}" for separator in ("__", "/", ".", ":"))
    )


@dataclass(slots=True)
class _StartedCall:
    """A tool call announced on the backend's stream, awaiting bridge correlation."""

    tool_call_id: str
    tool_name: str
    raw_input: dict[str, Any]


@dataclass
class BridgeRoute:
    """The tool calls of one session: the turn running on them."""

    key: str
    context: AgentContext[Any] | None = None
    """Context of the running turn (set by ``set_run_context``), None between turns."""
    prompt: str | Sequence[UserContent] | None = None
    """Prompt of the running turn (needed for a stub RunContext)."""
    environment: SessionEnvironment | None = None
    """Session environment of this route: its tool calls run in it and see its providers."""
    tracks_tool_starts: bool = False
    """Whether the active turn feeds ``ToolCallStartEvent``s into :meth:`note_tool_start`."""
    connections: WeakSet[Connection] = field(default_factory=WeakSet, repr=False)
    """MCP connections that have requested tools on this route."""
    last_tool_signature: tuple[tuple[str, str, str], ...] | None = field(default=None, repr=False)
    """Signature of session tools last active on this route (detects cross-turn changes)."""
    _started_calls: deque[_StartedCall] = field(default_factory=deque, repr=False)
    _call_started: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    def note_tool_start(
        self,
        tool_call_id: str,
        tool_name: str,
        raw_input: Mapping[str, Any] | None = None,
    ) -> None:
        """Record a ``ToolCallStartEvent`` from the backend so MCP calls match its ID."""
        self._started_calls.append(_StartedCall(tool_call_id, tool_name, dict(raw_input or {})))
        event = self._call_started
        self._call_started = asyncio.Event()
        event.set()

    def _pop_started_call(
        self, tool_name: str, args: Mapping[str, Any], *, any_args: bool = False
    ) -> str | None:
        """Take the announced call these arguments belong to.

        Args:
            tool_name: The tool called
            args: Its arguments
            any_args: Also take the oldest call announced with other arguments (a backend
                may announce them differently from how it sends them)
        """
        calls = [call for call in self._started_calls if _names_tool(call.tool_name, tool_name)]
        calls.sort(key=lambda call: call.tool_name != tool_name)  # Its plain name first
        matching = [call for call in calls if call.raw_input == args]
        matching = matching or [call for call in calls if any_args or not call.raw_input]
        if not matching:
            return None
        self._started_calls.remove(matching[0])
        return matching[0].tool_call_id

    async def resolve_tool_call_id(
        self,
        mcp_context: Context | None,
        tool_name: str,
        args: Mapping[str, Any],
    ) -> str:
        """Resolve the backend's ``tool_call_id`` for an incoming bridge call."""
        if (claude_id := _extract_claude_tool_call_id(mcp_context)) is not None:
            return claude_id
        if not self.tracks_tool_starts:
            return str(uuid4())
        # Of parallel calls of one tool, this one may be announced last: don't take the ID
        # of another one before giving its own start time to arrive.
        for wait, any_args in (
            (_SAME_ARGS_WAIT_SECONDS, False),
            (_TOOL_START_WAIT_SECONDS, True),
        ):
            with suppress(TimeoutError):
                async with asyncio.timeout(wait):
                    while True:
                        started = self._call_started
                        matched = self._pop_started_call(tool_name, args, any_args=any_args)
                        if matched is not None:
                            return matched
                        await started.wait()
        return str(uuid4())

    def record_connection(self, mcp_context: Context | None) -> None:
        """Remember the MCP connection serving this route for list-changed pushes."""
        if mcp_context is None:
            return
        with suppress(LookupError, RuntimeError, AttributeError):
            # Its ``ServerSession`` is made anew for each request, only this one stays
            self.connections.add(mcp_context.session._connection)


def _request_route() -> str:
    """The route the current MCP request came in on (the default outside HTTP)."""
    from fastmcp.server.dependencies import get_http_request

    try:
        request = get_http_request()
    except RuntimeError:  # No HTTP request in this context
        return DEFAULT_ROUTE
    return request.query_params.get(ROUTE_PARAM, DEFAULT_ROUTE)


def _is_annotation_of_type(annotation: Any, type_name: str) -> bool:
    """Check if annotation matches the given type name.

    Handles direct types, generics, forward references, and unions.
    """
    if annotation is None or annotation is inspect.Parameter.empty:
        return False
    return type_name in annotation_names(annotation)


def _get_context_params(fn: Callable[..., Any], type_name: str) -> list[inspect.Parameter]:
    """Get signature parameters whose annotation matches ``type_name``."""
    try:
        sig = get_forwardref_signature(fn)
    except ValueError, TypeError:
        return []
    return [p for p in sig.parameters.values() if _is_annotation_of_type(p.annotation, type_name)]


def _get_context_param_names(fn: Callable[..., Any], type_name: str) -> set[str]:
    """Get keyword-addressable parameter names matching ``type_name`` (for schema filtering)."""
    return get_params_matching_predicate(
        fn,
        lambda p: (
            p.kind != inspect.Parameter.POSITIONAL_ONLY
            and _is_annotation_of_type(p.annotation, type_name)
        ),
    )


def _create_stub_run_context(
    ctx: AgentContext[Any],
    prompt: str | Sequence[UserContent] | None = None,
) -> RunContext[Any]:
    """Create a stub RunContext from AgentContext for MCP bridge tool invocations.

    This provides a best-effort RunContext for tools that require it when
    invoked via MCP bridge. Not all fields can be populated accurately since
    we're outside of pydantic-ai's normal execution flow.

    Args:
        ctx: The AgentContext available in the bridge
        prompt: The current prompt being processed

    Returns:
        A RunContext with available information populated
    """
    match ctx.agent:
        case Agent():
            model = ctx.agent._model or TestModel()
        # case ACPAgent() | ClaudeCodeAgent():
        #     try:
        #         model = infer_model(ctx.agent.model_name or "test")
        #     except Exception:
        #         model = TestModel()
        case _:
            model = TestModel()
    # Create a minimal usage object
    return RunContext(
        deps=ctx.data,
        model=model,
        usage=RunUsage(),
        prompt=prompt,
        messages=[],
        tool_name=ctx.tool_name,
        tool_call_id=ctx.tool_call_id,
    )


def _extract_claude_tool_call_id(context: Context | None) -> str | None:
    """Extract Claude's original tool_call_id from request metadata, if present."""
    if context and (request_ctx := context.request_context) and request_ctx.meta:
        claude_tool_id = request_ctx.meta.get("claudecode/toolUseId")
        if isinstance(claude_tool_id, str):
            logger.debug("Extracted Claude tool_call_id", tool_call_id=claude_tool_id)
            return claude_tool_id
    return None


def _extract_tool_call_id(context: Context | None) -> str:
    """Extract Claude's original tool_call_id from request metadata, else a fresh UUID."""
    return _extract_claude_tool_call_id(context) or str(uuid4())


def _converted_arguments(
    tool: Tool, args: dict[str, Any], contexts: Collection[str]
) -> dict[str, Any]:
    """``args`` (JSON values) as the types the tool's function is annotated with.

    A native agent's tool calls go through the same pydantic-ai schema. Tools with a schema
    of their own (MCP and client tools) and functions pydantic has no schema for get their
    arguments as they are.

    Args:
        tool: The tool to call
        args: The arguments of the call
        contexts: Names of the function's context parameters (injected, not part of ``args``)

    Raises:
        ToolError: The arguments don't fit
    """
    from fastmcp.exceptions import ToolError
    from pydantic import PydanticSchemaGenerationError, PydanticUserError, ValidationError
    from pydantic_ai import Tool as PydanticAiTool, UserError

    if tool.schema_override:
        return args

    def call(**kwargs: Any) -> None: ...

    try:
        signature = create_modified_signature(tool.get_callable(), remove=list(contexts))
        update_signature(call, signature)
        schema = PydanticAiTool(call, takes_ctx=False, name=tool.name).function_schema
    except (
        PydanticSchemaGenerationError,
        PydanticUserError,
        UserError,
        ValueError,
        TypeError,
    ) as e:
        logger.debug("No argument types for a tool", tool=tool.name, error=str(e))
        return args
    if schema.single_arg_name is not None and schema.single_arg_name not in args:
        return args  # Its default
    try:
        # Not ``validator``: that one takes a single model's fields without its parameter name
        return schema.revalidate(args)
    except ValidationError as e:
        msg = f"Tool {tool.name!r} called with invalid args.\n\nValidation error: {e}"
        raise ToolError(msg) from e


def _annotations_resolve(fn: Any) -> bool:
    """Whether the type hints of ``fn`` resolve (so a schema built from them is accurate)."""
    try:
        get_type_hints(fn)
    except Exception:  # noqa: BLE001
        return False
    return True


@dataclass
class ToolManagerBridge:
    """Exposes a node's tools as an MCP server for ACP agents.

    This bridge allows external ACP agents to access our internal toolsets
    (SubagentTools, AgentManagementTools, etc.) via HTTP MCP transport.

    The node's existing context is used for tool invocations, providing
    pool access and proper configuration without reconstruction.

    Example:
        ```python
        bridge = ToolManagerBridge(node=agent)
        async with bridge.set_run_context(...):
            # Bridge is running, get MCP config for ACP agent
            mcp_config = bridge.get_mcp_server_config()
            # Pass to ACP agent...
        ```
    """

    node: BaseAgent[Any, Any]
    """The node whose tools to expose."""

    server_name: str | None = None
    """Name for the MCP server."""

    find_route: Callable[[Mapping[str, Any]], Awaitable[str | None]] | None = None
    """Finds the route of a tool call from its request's ``_meta`` (None: by the URL).

    For a backend that reaches the bridge over one connection for all its sessions, so on
    one URL, and names the session in the request instead (OpenCode)."""

    token: str = field(default_factory=lambda: secrets.token_urlsafe(32), init=False, repr=False)
    """Bearer token a caller must send (see :attr:`headers`)."""

    _routes: dict[str, BridgeRoute] = field(default_factory=dict, init=False, repr=False)
    """Routes by key (one per session reaching the bridge; see ``url_for``)."""

    _mcp: FastMCP | None = field(default=None, init=False, repr=False)
    """FastMCP server instance."""

    _server: Server | None = field(default=None, init=False, repr=False)
    """Uvicorn server instance."""

    _server_task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    """Background task running the server."""

    _actual_port: int | None = field(default=None, init=False, repr=False)
    """Actual port the server is bound to."""

    _socket: socket.socket | None = field(default=None, init=False, repr=False)
    """The listening socket (bound by us, served by uvicorn)."""

    _start_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)
    """Serializes lazy starts from concurrent sessions."""

    @property
    def is_running(self) -> bool:
        """Whether the bridge HTTP server is started and bound."""
        return self._actual_port is not None

    async def ensure_started(self) -> None:
        """Start the bridge if it isn't running yet (safe under concurrency)."""
        if self._actual_port is not None:
            return
        async with self._start_lock:
            if self._actual_port is None:
                await self.start()

    def route(self, key: str = DEFAULT_ROUTE) -> BridgeRoute:
        """The route ``key`` (created on first use, then kept)."""
        if (route := self._routes.get(key)) is None:
            route = self._routes[key] = BridgeRoute(key)
        return route

    def drop_route(self, key: str) -> None:
        """Forget route ``key`` (its session ended)."""
        if key != DEFAULT_ROUTE:
            self._routes.pop(key, None)

    def context(self, key: str = DEFAULT_ROUTE) -> AgentContext[Any] | None:
        """Context of the turn running on route ``key``, if one is."""
        route = self._routes.get(key)
        return route.context if route is not None else None

    async def call_route(self, context: Context | None) -> BridgeRoute:
        """The route of the tool call with request context ``context``."""
        if self.find_route is not None:
            request = context.request_context if context is not None else None
            meta = request.meta if request is not None else None
            if (key := await self.find_route(meta or {})) is not None:
                return self.route(key)
        return self.route(_request_route())

    async def _session_tools(self, environment: SessionEnvironment | None) -> list[Tool]:
        """Enabled tools contributed by ``environment``'s session-scoped providers."""
        if environment is None or not environment.providers:
            return []
        return [
            tool
            for provider in environment.providers
            for tool in await provider.get_tools()
            if tool.enabled
        ]

    async def _agent_tool_names(self) -> set[str]:
        """Names of the agent's own tools as served (they win over session tools)."""
        if self._mcp is None:
            return set()
        return {tool.name for tool in await self._mcp.local_provider.list_tools()}

    async def has_session_tools(self, environment: SessionEnvironment | None) -> bool:
        """Whether ``environment`` contributes any enabled session tools."""
        return bool(await self._session_tools(environment))

    async def route_tool(self, route: str, tool_name: str) -> Tool | None:
        """The session tool that a call of ``tool_name`` on ``route`` runs, if it is one.

        None for a name the agent has a tool of its own for: that one is served.
        """
        bridge_route = self._routes.get(route)
        if bridge_route is None or tool_name in await self._agent_tool_names():
            return None
        for tool in await self._session_tools(bridge_route.environment):
            if tool.name == tool_name:
                return tool
        return None

    async def _tool_signature(
        self, environment: SessionEnvironment | None
    ) -> tuple[tuple[str, str, str], ...]:
        tools = await self._session_tools(environment)
        return tuple(
            (
                tool.name,
                tool.description or "",
                json.dumps(tool.schema["function"].get("parameters", {}), sort_keys=True),
            )
            for tool in tools
        )

    async def set_route_environment(
        self,
        route: str = DEFAULT_ROUTE,
        environment: SessionEnvironment | None = None,
    ) -> bool:
        """Bind ``environment`` to ``route`` and notify its MCP sessions if its tools changed.

        Returns whether the route's session tool set changed from its previous value.
        """
        bridge_route = self.route(route)
        bridge_route.environment = environment
        signature = await self._tool_signature(environment)
        previous = bridge_route.last_tool_signature
        bridge_route.last_tool_signature = signature
        if (previous or ()) != signature:  # Clients may be connected before the first turn
            await self.notify_route_tools_changed(route)
        return previous is not None and previous != signature

    async def notify_route_tools_changed(self, route: str = DEFAULT_ROUTE) -> None:
        """Tell the MCP clients connected on ``route`` that its tools changed.

        Clients of the 2026-07-28 protocol get it on the change stream they opened, older
        ones on their connection.
        """
        if self._mcp is not None:
            await self._mcp.notify_tools_changed()
        bridge_route = self._routes.get(route)
        if bridge_route is None:
            return
        for connection in list(bridge_route.connections):
            with suppress(Exception):
                await connection.send_tool_list_changed()

    async def __aenter__(self) -> Self:
        """Start the MCP server."""
        await self.start()
        return self

    async def __aexit__(self, *args: object) -> None:
        """Stop the MCP server."""
        await self.stop()

    async def start(self) -> None:
        """Start the HTTP MCP server in the background."""
        from fastmcp import FastMCP

        self._mcp = FastMCP(name=self.resolved_server_name)
        await self._register_tools()
        self._mcp.add_provider(self._make_route_provider())
        self._subscribe_to_tool_changes()
        await self._start_server()

    async def stop(self) -> None:
        """Stop the HTTP MCP server."""
        # Unsubscribe from tool changes
        self._unsubscribe_from_tool_changes()

        try:
            if self._server:
                self._server.should_exit = True
                if self._server_task:
                    try:
                        await asyncio.wait_for(self._server_task, timeout=5.0)
                    except TimeoutError:
                        self._server_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await self._server_task
                    except Exception:  # The server failed: stopping it still goes on
                        logger.exception("ToolManagerBridge server failed")
        finally:
            self._server = None
            self._server_task = None
            if self._socket is not None:
                self._socket.close()
                self._socket = None
            self._mcp = None
            self._actual_port = None
        logger.info("ToolManagerBridge stopped")

    def _subscribe_to_tool_changes(self) -> None:
        """Subscribe to tool changes from all agent-level providers via signals."""
        with without_session_environment():
            for provider in self.node.tools.providers:
                provider.tools_changed.connect(self._on_tools_changed)

    def _unsubscribe_from_tool_changes(self) -> None:
        """Disconnect from tool change signals on all agent-level providers."""
        with without_session_environment():
            for provider in self.node.tools.providers:
                provider.tools_changed.disconnect(self._on_tools_changed)

    async def _on_tools_changed(self, event: ResourceChangeEvent) -> None:
        """Handle tool changes from a provider."""
        logger.info(
            "Tools changed in provider, refreshing MCP tools",
            provider=event.provider_name,
            provider_kind=event.provider_kind,
        )
        if self._mcp:
            await self._refresh_tools()

    async def _refresh_tools(self) -> None:
        """Refresh the tools registered with the MCP server, and announce the change.

        Clients on 2026-07-28 connections hear of it on their ``subscriptions/listen``
        streams (``notify_tools_changed``), with or without a request in flight. Earlier
        protocol versions get FastMCP's in-request notification when the change happens
        during a request, and otherwise see it on their next ``tools/list``.
        """
        if not self._mcp:
            return

        provider = self._mcp.local_provider
        current_names = {tool.name for tool in await provider.list_tools()}
        with without_session_environment():
            new_tools = await self.node.tools.get_tools(state="enabled")
        new_names = {t.name for t in new_tools}
        # Remove tools that are no longer present
        for name in current_names - new_names:
            provider.remove_tool(name)
        # Add/update tools (removed first: re-adding replaces the schema too)
        for tool in new_tools:
            if tool.name in current_names:
                provider.remove_tool(tool.name)
            self._register_single_tool(tool)
        await self._mcp.notify_tools_changed()

    @property
    def port(self) -> int:
        """Get the actual port the server is running on."""
        if self._actual_port is None:
            raise RuntimeError("Server not started")
        return self._actual_port

    @property
    def url(self) -> str:
        """URL of the default route (the agent's default session)."""
        return f"http://127.0.0.1:{self.port}/mcp"

    @property
    def headers(self) -> dict[str, str]:
        """HTTP headers a backend must send to the bridge: put them in its MCP config."""
        return {"Authorization": f"Bearer {self.token}"}

    def url_for(self, key: str = DEFAULT_ROUTE) -> str:
        """URL of route ``key``: give each session's backend connection its own."""
        if key == DEFAULT_ROUTE:
            return self.url
        return f"{self.url}?{ROUTE_PARAM}={quote(key, safe='')}"

    @property
    def resolved_server_name(self) -> str:
        """Get the server name."""
        return self.server_name or f"agentpool-{self.node.name}-tools"

    async def _register_tools(self) -> None:
        """Register all agent-level node tools with the FastMCP server."""
        if not self._mcp:
            return

        with without_session_environment():
            tools = await self.node.tools.get_tools(state="enabled")
        for tool in tools:
            self._register_single_tool(tool)
        logger.info("Registered tools with MCP bridge", tools=[t.name for t in tools])

    def _make_route_provider(self) -> Any:
        """Build a dynamic FastMCP provider serving each route's ``SessionEnvironment`` tools."""
        from fastmcp.server.dependencies import get_context
        from fastmcp.server.providers import Provider

        bridge = self

        class _RouteToolsProvider(Provider):
            async def get_tasks(self) -> Sequence[Any]:
                # Route tools are session-scoped and never background tasks; returning []
                # also avoids probing HTTP request state during server startup.
                return []

            def _current_route(self) -> BridgeRoute:
                route = bridge.route(_request_route())
                with suppress(LookupError):
                    route.record_connection(get_context())
                return route

            async def _list_tools(self) -> Sequence[FastMCPTool]:
                route = self._current_route()
                tools = await bridge._session_tools(route.environment)
                if not tools:
                    return []
                static_names = await bridge._agent_tool_names()
                seen: set[str] = set()
                wrapped: list[FastMCPTool] = []
                for tool in tools:
                    if tool.name in static_names or tool.name in seen:
                        continue
                    seen.add(tool.name)
                    wrapped.append(bridge._wrap_tool(tool))
                return wrapped

            async def _get_tool(self, name: str, version: Any = None) -> FastMCPTool | None:
                route = self._current_route()
                for tool in await bridge._session_tools(route.environment):
                    if tool.name == name:
                        return bridge._wrap_tool(tool)
                return None

        return _RouteToolsProvider()

    def _register_single_tool(self, tool: Tool) -> None:
        """Register a single tool with the FastMCP server."""
        if not self._mcp:
            return
        self._mcp.add_tool(self._wrap_tool(tool))

    def _wrap_tool(self, tool: Tool) -> FastMCPTool:
        """Wrap an agentpool ``Tool`` as a FastMCP ``Tool`` with context bridging."""
        from fastmcp.exceptions import ToolError as FastMCPToolError
        from fastmcp.tools import Tool as FastMCPTool

        class _BridgeTool(FastMCPTool):
            """Custom FastMCP Tool that wraps a agentpool Tool.

            This allows us to use our own schema and invoke tools with AgentContext.
            """

            def __init__(self, tool: Tool, bridge: ToolManagerBridge) -> None:
                from agentpool.mcp_server.client import MCP_OUTPUT_SCHEMA

                # Get input schema from our tool
                schema = tool.schema["function"]
                input_schema = schema.get("parameters", {"type": "object", "properties": {}})
                # Filter out context parameters - they're auto-injected by the bridge
                fn = tool.get_callable()
                context_params = _get_context_param_names(fn, "AgentContext")
                run_context_params = _get_context_param_names(fn, "RunContext")
                all_context_params = context_params | run_context_params
                filtered_schema = filter_schema_params(input_schema, all_context_params)
                super().__init__(
                    name=tool.name,
                    description=tool.description or "No description",
                    parameters=cast(dict[str, Any], filtered_schema),
                    annotations=tool.hints.to_mcp(),
                    # An MCP tool keeps its server's output schema (its results conform);
                    # native tools have none: their return annotations aren't a contract.
                    output_schema=tool.meta.get(MCP_OUTPUT_SCHEMA),
                )
                # Set these AFTER super().__init__() to avoid being overwritten
                self._tool = tool
                self._bridge = bridge
                # A schema from annotations that don't resolve is a guess: don't enforce it
                self._check_args = _annotations_resolve(fn)

            def _validate(self, args: dict[str, Any]) -> None:
                """Check ``args`` against the advertised parameters (context ones excluded).

                Raises:
                    ToolError: They don't match (an error result the model sees)
                """
                import jsonschema

                if not self._check_args:
                    return
                try:
                    jsonschema.validate(args, self.parameters)
                except jsonschema.ValidationError as e:
                    msg = (
                        f"Tool {self._tool.name!r} called with invalid args. "
                        f"Ensure args match the schema.\n\nValidation error: {e.message}"
                    )
                    raise FastMCPToolError(msg) from e
                except jsonschema.SchemaError:  # A schema we can't check against
                    pass

            async def run(self, arguments: dict[str, Any]) -> FastMCPToolResult:
                """Execute the wrapped tool with context bridging."""
                from fastmcp.server.dependencies import get_context
                from fastmcp.tools import ToolResult as FastMCPToolResult
                from mcp.types import TextContent

                args = arguments.copy()
                self._validate(args)

                # Get FastMCP context from context variable (not passed as parameter)
                try:
                    mcp_context: Context | None = get_context()
                except LookupError:
                    mcp_context = None
                # Derive per-call context from the context of the turn on this route
                route = await self._bridge.call_route(mcp_context)
                route.record_connection(mcp_context)
                tc_id = await route.resolve_tool_call_id(mcp_context, self._tool.name, args)
                base = route.context or self._bridge.node.get_context()
                args_ = args.copy()
                ctx = replace(base, tool_name=self._tool.name, tool_call_id=tc_id, tool_input=args_)
                # Invoke with context - copy args since invoke_tool_with_context
                # modifies kwargs in-place to inject context parameters
                # The turn's session acts (``agent.active_session``), in its environment:
                # this is the server's task, which has neither
                acting = (
                    activate(self._bridge.node, ctx.runtime)
                    if ctx.runtime is not None
                    else nullcontext()
                )
                with acting, use_session_environment(route.environment):
                    result = await self._bridge.invoke_tool_with_context(
                        self._tool, ctx, args, prompt=route.prompt
                    )
                # Take in what was injected into this session's turn meanwhile
                runtime = ctx.runtime or self._bridge.node.runtime()
                converted = self._to_mcp_result(result)
                if injection := await runtime.injections.consume():
                    # Already wrapped in XML tags by the PromptInjectionManager
                    text = TextContent(type="text", text=injection)
                    return FastMCPToolResult(
                        content=[*converted.content, text],
                        structured_content=converted.structured_content,
                        meta=converted.meta,
                    )
                return converted

            def _from_mcp_text(self, result: list[Any]) -> bool:
                """Whether ``result`` is the text blocks of an MCP tool without output schema."""
                return (
                    self._tool.source == "mcp"
                    and self.output_schema is None
                    and all(isinstance(item, str) for item in result)
                )

            def _to_mcp_result(self, result: Any) -> FastMCPToolResult:
                """Convert a tool's result into an MCP tool result.

                A pydantic-ai ``ToolReturn`` is its value (as structured content plus its
                JSON, or as text) followed by its extra content; images, audio and files
                become MCP content blocks. Plain values go through FastMCP's conversion.
                """
                from fastmcp.tools import ToolResult as FastMCPToolResult
                from pydantic_ai import ToolReturn

                from agentpool.mcp_server.conversions import is_rich_content, to_mcp_content
                from agentpool.tools.base import ToolResult as AgentPoolToolResult

                match result:
                    case AgentPoolToolResult(content=content, structured_content=structured):
                        blocks = to_mcp_content(content)
                        return FastMCPToolResult(content=blocks, structured_content=structured)
                    case ToolReturn(return_value=value, content=extra):
                        base = self._to_mcp_result(value)
                        return FastMCPToolResult(
                            content=[*base.content, *to_mcp_content(extra)],
                            structured_content=base.structured_content,
                            meta=base.meta,
                        )
                    case _ if is_rich_content(result):
                        return FastMCPToolResult(content=to_mcp_content(result))
                    case list() if self._from_mcp_text(result):  # Its text blocks, each one
                        return FastMCPToolResult(content=to_mcp_content(result))
                    case _:
                        return self.convert_result(result)

        return _BridgeTool(tool=tool, bridge=self)

    @asynccontextmanager
    async def set_run_context(
        self,
        context: AgentContext[Any],
        prompt: str | Sequence[UserContent] | None = None,
        *,
        route: str = DEFAULT_ROUTE,
        track_tool_starts: bool = False,
    ) -> AsyncGenerator[BridgeRoute]:
        """Make ``context`` the context of tool calls on ``route`` while a turn runs.

        Tool calls coming in on the route derive their context from it (``replace``).

        Args:
            context: Base AgentContext of the turn (deps, input_provider, runtime, ...)
            prompt: The turn's prompt (needed for a stub RunContext)
            route: Route of the turn's session (see :meth:`url_for`)
            track_tool_starts: Whether the caller feeds ``ToolCallStartEvent``s into
                :meth:`BridgeRoute.note_tool_start` for tool-call ID correlation
        """
        bridge_route = self.route(route)
        bridge_route.context = context
        bridge_route.prompt = prompt
        bridge_route.tracks_tool_starts = track_tool_starts
        bridge_route._started_calls.clear()
        try:
            await self.set_route_environment(route, current_session_environment())
            yield bridge_route
        finally:
            if bridge_route.context is context:  # Not taken over by a later turn
                bridge_route.context = None
                bridge_route.prompt = None
                bridge_route.tracks_tool_starts = False
                bridge_route._started_calls.clear()
                # The environment stays until the next turn, as do the tools clients listed

    async def invoke_tool_with_context(
        self,
        tool: Tool,
        ctx: AgentContext[Any],
        kwargs: dict[str, Any],
        *,
        prompt: str | Sequence[UserContent] | None = None,
    ) -> Any:
        """Invoke a tool with proper context injection and hooks.

        Handles tools that expect AgentContext, RunContext, or neither.
        Runs pre/post tool hooks if configured on the node.
        """
        from fastmcp.exceptions import ToolError

        if hooks := self.node.hooks:
            pre_result = await hooks.run_pre_tool_hooks(
                agent_name=ctx.node_name,
                tool_name=tool.name,
                tool_input=kwargs,
                session_id=None,
                env=self.node.env,
            )
            if pre_result.get("decision") == "deny":
                # An error result: the agent's model is told and goes on
                reason = pre_result.get("reason", "Blocked by pre-tool hook")
                raise ToolError(f"Tool {tool.name!r} was blocked: {reason}")
            # Apply modified input if provided
            if modified := pre_result.get("modified_input"):
                kwargs.update(modified)

        fn = tool.get_callable()
        tool_input = dict(kwargs)  # What hooks see: the caller's arguments, no contexts
        # Inject AgentContext / RunContext parameters (positional-only params go in pos_args
        # so tools like ClientTools can accept arbitrary keyword argument names like "ctx").
        agent_params = _get_context_params(fn, "AgentContext")
        run_params = _get_context_params(fn, "RunContext")
        contexts = {p.name: p.kind for p in (*agent_params, *run_params)}
        for name, kind in contexts.items():
            if kind != inspect.Parameter.POSITIONAL_ONLY:  # The caller's value isn't used
                kwargs.pop(name, None)
        kwargs = _converted_arguments(tool, kwargs, contexts)
        stub_run_ctx = _create_stub_run_context(ctx, prompt=prompt) if run_params else None
        pos_args: list[Any] = []
        param_values: dict[str, Any] = {p.name: ctx for p in agent_params}
        if stub_run_ctx is not None:
            param_values |= {p.name: stub_run_ctx for p in run_params}
        for param in (*agent_params, *run_params):
            if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                continue
            kwargs[param.name] = param_values[param.name]
        if any(p.kind == inspect.Parameter.POSITIONAL_ONLY for p in (*agent_params, *run_params)):
            pos_args.extend(
                param_values[param.name]
                for param in get_forwardref_signature(fn).parameters.values()
                if param.kind == inspect.Parameter.POSITIONAL_ONLY and param.name in param_values
            )

        start_time = time.perf_counter()
        result = fn(*pos_args, **kwargs)
        if inspect.isawaitable(result):
            result = await result
        duration_ms = (time.perf_counter() - start_time) * 1000
        if hooks:
            await hooks.run_post_tool_hooks(
                agent_name=ctx.node_name,
                tool_name=tool.name,
                tool_input=tool_input,
                tool_output=result,
                duration_ms=duration_ms,
                session_id=None,
                env=self.node.env,
            )

        return result

    async def _start_server(self) -> None:
        """Start the uvicorn server in the background, and wait until it serves."""
        import uvicorn

        if not self._mcp:
            raise RuntimeError("MCP server not initialized")

        # Bind the port ourselves and hand uvicorn the bound socket: the port reported is
        # the one served on, with no gap in which another process could take it.
        # It stays non-inheritable (uvicorn serves it in this process): a child process
        # holding it could accept the backends' requests and read the token.
        self._socket = sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", 0))
            app = BearerAuth(self._mcp.http_app(transport="http"), self.token)
            cfg = uvicorn.Config(app=app, log_level="warning", ws="websockets-sansio")
            self._server = server = uvicorn.Server(cfg)
            name = f"mcp-bridge-{self.resolved_server_name}"
            coro = server.serve(sockets=[sock])
            # In a fresh context: requests are served in copies of it, and a turn may have
            # started the bridge. Calls of other sessions must not run in that turn's.
            self._server_task = task = asyncio.create_task(coro, name=name, context=ContextVars())
            await wait_until_started(server, task)
        except BaseException:
            with anyio.CancelScope(shield=True):  # Cleanup survives a cancelled start
                await self.stop()
            raise
        self._actual_port = sock.getsockname()[1]
        logger.info("ToolManagerBridge started", url=self.url)
