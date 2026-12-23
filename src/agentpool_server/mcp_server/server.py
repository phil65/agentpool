"""MCP protocol server implementation using FastMCP decorators."""

import asyncio
from typing import TYPE_CHECKING, Annotated, Any, assert_never

import mcp
from mcp import types

import agentpool
from agentpool.log import get_logger
from agentpool.mcp_server import constants
from agentpool_server import BaseServer
from agentpool_server.mcp_server.asking import ServedResult, ServedRuns


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable
    from contextlib import AbstractAsyncContextManager

    from evented.event_data import EventData
    from fastmcp import FastMCP
    from fastmcp.server.auth import AuthProvider
    from fastmcp.tools.base import ToolResult
    from fastmcp.tools.function_tool import FunctionTool as FastMCPFunctionTool
    from fastmcp_events import EventBatch, EventPoll
    from mcp.server.context import ServerRequestContext
    from mcp.server.lowlevel.server import LifespanResultT

    from agentpool import AgentPool, MessageNode
    from agentpool.sessions.activity import ActivityKind
    from agentpool_config.pool_server import (
        MCPAuthConfig,
        MCPPoolServerConfig,
        PublishedSourceConfig,
    )

    LifespanHandler = Callable[
        [FastMCP[LifespanResultT]],
        AbstractAsyncContextManager[LifespanResultT],
    ]

logger = get_logger(__name__)

ACTIVITY_POLL_MS = 500
MESSAGE_RESOURCE = "agentpool://sessions/{session_id}/messages/{message_id}"
SESSION_TOOL_HINT = (
    "Start without `session` for a new task; pass the returned `session` ID to continue "
    "the same conversation (e.g. to answer a question or follow up)."
)
SESSION_PARAM_DESCRIPTION = (
    "Session ID returned by a previous call to continue that conversation; "
    "omit to start a new session."
)
UNPUBLISHED_FIELDS = frozenset({"source", "timestamp", "metadata", "body"})
"""Event source fields a published event leaves out: the event has its own topic and
timestamp, and an email's body is content, not triage (SEP-3415 payload minimality)."""


def published_payload(event: EventData) -> dict[str, Any]:
    """The ``data`` of a published source event: its own fields, without the content."""
    return event.model_dump(mode="json", exclude=set(UNPUBLISHED_FIELDS))


class MCPServer(BaseServer):
    """MCP protocol server implementation using FastMCP decorators.

    This server uses FastMCP's native @tool and @prompt decorators for
    cleaner, more maintainable code. Tools and prompts from the pool are
    registered dynamically using the same decorator pattern.
    """

    def __init__(
        self,
        pool: AgentPool[Any],
        config: MCPPoolServerConfig,
        lifespan: LifespanHandler | None = None,
        instructions: str | None = None,
        name: str = "agentpool-server",
        raise_exceptions: bool = False,
    ) -> None:
        """Initialize server with agent pool.

        Args:
            pool: AgentPool to expose through MCP
            config: Server configuration
            name: Server name for MCP protocol
            lifespan: Lifespan context manager
            instructions: Instructions for server usage
            raise_exceptions: Whether to raise exceptions during server start
        """
        from fastmcp import FastMCP

        from agentpool.resource_providers.pool import PoolResourceProvider

        super().__init__(pool, name=name, raise_exceptions=raise_exceptions)
        match config.serve_nodes:
            case True:
                nodes: list[str] | None = None
            case False:
                nodes = []
            case list() as names:
                nodes = names
        self.provider = PoolResourceProvider(pool, nodes=nodes)
        self.runs = ServedRuns(pool)
        """Runs of the served nodes, and the ones waiting for the user's answer."""
        self.config = config

        self._tools_registered = False

        if config.auth is not None and config.transport == "stdio":
            msg = "auth applies to HTTP transports (sse, streamable-http), not stdio"
            raise ValueError(msg)
        if config.publish_sources:
            lifespan = self._with_published_sources(lifespan)
        self.fastmcp = FastMCP(
            instructions=instructions,
            lifespan=lifespan,
            version=agentpool.__version__,
            auth=auth_provider(config.auth) if config.auth is not None else None,
        )
        self.server = self.fastmcp._mcp_server
        if config.background_tasks:
            try:
                from fastmcp_tasks import TasksExtension
            except ImportError as e:
                msg = "background_tasks needs the mcp-tasks extra: pip install agentpool[mcp-tasks]"
                raise ImportError(msg) from e

            extension = TasksExtension(url=config.tasks_url, execution_ttl=config.tasks_ttl)
            self.fastmcp.add_extension(extension)
        if config.serve_events:
            self._register_activity_events()
        if config.serve_prompts is not False:
            from agentpool_server.mcp_server.prompts_provider import PoolPromptsProvider

            names = config.serve_prompts if isinstance(config.serve_prompts, list) else None
            self.fastmcp.add_provider(PoolPromptsProvider(pool.prompt_manager, names))
        if config.serve_skills:
            from agentpool_server.mcp_server.skills_provider import PoolSkillsProvider

            self.fastmcp.add_provider(PoolSkillsProvider(pool.skills))

        # Register static handlers
        self._register_logging_handlers()

    def _register_activity_events(self) -> None:
        """Publish the pool's activity feed: ``session.<kind>`` types and ``pool.event``."""
        from fastmcp_events import EventsExtension

        from agentpool_server.mcp_server.activity_events import ACTIVITY_EVENT_MODELS

        extension = EventsExtension()
        self.fastmcp.add_extension(extension)
        for kind, (name, model) in ACTIVITY_EVENT_MODELS.items():
            extension.event(name)(model)
            extension.reader(model)(self._activity_reader(kind))
        self._register_message_resource()

    def _with_published_sources(self, lifespan: LifespanHandler | None) -> LifespanHandler:
        """``lifespan``, with the ``publish_sources`` running while the server runs."""
        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def run(app: FastMCP[Any]) -> AsyncGenerator[Any]:
            tasks = [
                asyncio.create_task(self._publish(source), name=f"publish-{source.name}")
                for source in self.config.publish_sources
                if source.enabled
            ]
            try:
                if lifespan is None:
                    yield {}
                else:
                    async with lifespan(app) as result:
                        yield result
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

        return run

    async def _publish(self, config: PublishedSourceConfig) -> None:
        """Publish the events of one source as ``pool.event`` (topic: its name)."""
        from evented.base import EventSource

        try:
            async with EventSource.from_config(config) as source:
                async for event in source.events():
                    self.pool.activity.event(config.name, published_payload(event))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Published event source failed", source=config.name)

    def _register_message_resource(self) -> None:
        """The resource a ``session.turn_completed`` subscriber reads the whole answer from.

        Event payloads stay minimal (SEP-3415): they carry the answer's ``message_id`` and a
        preview, and the content is read here.
        """
        from fastmcp.exceptions import ResourceError
        from pydantic_core import to_json

        storage = self.pool.storage

        async def session_message(session_id: str, message_id: str) -> str:
            message = await storage.get_message(message_id, session_id=session_id)
            if message is None or message.session_id not in (None, session_id):
                raise ResourceError(f"No message {message_id!r} in session {session_id!r}")
            content = message.content
            return content if isinstance(content, str) else to_json(content, fallback=str).decode()

        self.fastmcp.resource(
            MESSAGE_RESOURCE,
            name="session_message",
            description="A stored message of a pool session (text, or JSON for structured output)",
        )(session_message)

    def _activity_reader(self, kind: ActivityKind) -> Callable[[EventPoll], EventBatch]:
        """The reader of the event type for ``kind`` entries of the activity feed.

        fastmcp checks each event against the kind's model and applies its
        ``for_subscription`` filter; the reader narrows by the same arguments
        so that ``max_events`` counts matching entries only.
        """
        from fastmcp_events import Event, EventBatch

        from agentpool_server.mcp_server.activity_events import topic_matches

        def read(poll: EventPoll) -> EventBatch:
            feed = self.pool.activity
            if poll.cursor is None or not poll.cursor.isdigit():  # From now
                return EventBatch(
                    cursor=str(feed.position),
                    truncated=poll.cursor is not None,
                    next_poll_ms=ACTIVITY_POLL_MS,
                )
            window = feed.since(int(poll.cursor))
            agent, session_id = poll.arguments.get("agent"), poll.arguments.get("session_id")
            topic = poll.arguments.get("topic")  # pool.event only
            matching = [
                entry
                for entry in window.entries
                if entry.kind == kind
                and agent in (None, entry.agent)
                and session_id in (None, entry.session_id)
                and (kind != "event" or topic_matches(entry.data["topic"], topic))
            ]
            # max_events has no lower bound in fastmcp_events: below 1 nothing fits
            limit = None if poll.max_events is None else max(poll.max_events, 0)
            has_more = limit is not None and len(matching) > limit
            batch = matching[:limit] if has_more else matching
            if has_more:  # Resume after the last delivered entry (none: where it was)
                cursor = str(batch[-1].seq) if batch else poll.cursor
            else:
                cursor = str(window.position)
            return EventBatch(
                events=[
                    Event(data=e.to_payload(), event_id=str(e.seq), timestamp=e.timestamp)
                    for e in batch
                ],
                cursor=cursor,
                truncated=window.truncated,
                has_more=has_more,
                next_poll_ms=ACTIVITY_POLL_MS,
            )

        return read

    async def _register_pool_tools(self) -> None:
        """Register all pool tools on the FastMCP server."""
        if self._tools_registered:
            return

        nodes = self.provider.served_nodes()
        for node in nodes:
            tool = node.to_tool()
            description = (
                f"{tool.description}\n\n{SESSION_TOOL_HINT}"
                if tool.description
                else SESSION_TOOL_HINT
            )
            # Optional task mode: clients that opt in get a task, all others a normal call
            registered = self._build_ask_tool(
                node,
                name=tool.name,
                description=description,
                annotations=tool.hints.to_mcp(),
                returns=tool.fn.__annotations__.get("return", Any),
            )
            self.fastmcp.add_tool(registered)

        self._tools_registered = True
        logger.info("Registered MCP tools", count=len(nodes))

    def _build_ask_tool(
        self,
        node: MessageNode[Any, Any],
        *,
        name: str,
        description: str,
        annotations: types.ToolAnnotations | None,
        returns: Any,
    ) -> FastMCPFunctionTool:
        """Build the MCP tool of ``node``: runs in its own session and can ask the user."""
        from fastmcp import Context
        from fastmcp.tools.function_tool import FunctionTool as FastMCPFunctionTool
        from pydantic import Field

        registered: FastMCPFunctionTool | None = None

        async def ask(prompt: str, ctx: Context, session: str | None = None) -> Any:
            result = await self.runs.call(node, prompt, ctx, session=session)
            if isinstance(result, types.InputRequiredResult):
                return result
            assert registered is not None
            return _with_session(registered, result)

        ask.__annotations__ = {
            "prompt": str,
            "session": Annotated[str | None, Field(description=SESSION_PARAM_DESCRIPTION)],
            "ctx": Context,
            "return": returns | types.InputRequiredResult,
        }
        registered = FastMCPFunctionTool.from_function(
            ask,
            name=name,
            description=description,
            annotations=annotations,
            task=self.config.background_tasks,
        )
        return registered

    def _register_logging_handlers(self) -> None:
        """Register logging-related handlers.

        The set-level handler wraps FastMCP's own handler (which stores the
        client's requested level on its connection) and additionally adjusts
        the local logger level.
        """
        fastmcp_set_level = self.server.get_request_handler("logging/setLevel")

        async def handle_set_level(
            ctx: ServerRequestContext[Any], params: types.SetLevelRequestParams
        ) -> types.EmptyResult:
            """Handle logging level changes."""
            level = params.level
            try:
                if fastmcp_set_level is not None:
                    await fastmcp_set_level.handler(ctx, params)
                logger.setLevel(constants.MCP_TO_LOGGING[level])
                data = f"Log level set to {level}"
                # Logging is deprecated in MCP 2026-07-28 (SEP-2577), still used by older clients
                await ctx.session.send_log_message(level, data, logger=self.name)  # ty: ignore[deprecated]
            except Exception as exc:
                msg = "Error setting log level"
                raise mcp.MCPError(types.INTERNAL_ERROR, msg, str(exc)) from exc
            return types.EmptyResult()

        async def handle_progress(
            ctx: ServerRequestContext[Any], params: types.ProgressNotificationParams
        ) -> None:
            """Handle progress notifications from client."""
            logger.debug(
                "Progress notification",
                token=params.progress_token,
                progress=params.progress,
                total=params.total,
                message=params.message,
            )

        self.server.add_request_handler(
            "logging/setLevel", types.SetLevelRequestParams, handle_set_level
        )
        self.server.add_notification_handler(
            "notifications/progress", types.ProgressNotificationParams, handle_progress
        )

    async def _start_async(self) -> None:
        """Start the server (blocking async - runs until stopped)."""
        # Register pool tools before starting
        await self._register_pool_tools()

        # Start FastMCP server
        if self.config.transport == "stdio":
            await self.fastmcp.run_async(transport=self.config.transport)
        else:
            await self.fastmcp.run_async(
                transport=self.config.transport,
                host=self.config.host,
                port=self.config.port,
                **self.http_options(),
            )

    async def shutdown(self) -> None:
        """Cancel the served runs still waiting for their user's answer, then shut down."""
        self.runs.close()
        await super().shutdown()

    def http_options(self) -> dict[str, Any]:
        """HTTP transport options: CORS for ``cors_origins``, which pass the origin check."""
        if not (origins := self.config.cors_origins):
            return {}
        from starlette.middleware import Middleware
        from starlette.middleware.cors import CORSMiddleware

        cors = Middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["*"],
            expose_headers=["Mcp-Session-Id"],
        )
        return {"middleware": [cors], "allowed_origins": origins}

    @property
    def current_session(self) -> mcp.ServerSession:
        """Get current session from the active FastMCP request context."""
        from fastmcp.server.dependencies import get_context

        return get_context().session

    async def report_progress(
        self,
        progress: float,
        total: float | None = None,
        message: str | None = None,
    ) -> None:
        """Report progress for the current operation."""
        from fastmcp.server.dependencies import get_context

        await get_context().report_progress(progress, total=total, message=message)

    @property
    def client_info(self) -> mcp.Implementation | None:
        """Get client info from current session."""
        session = self.current_session
        if not session.client_params:
            return None
        return session.client_params.client_info


def _with_session(tool: FastMCPFunctionTool, result: ServedResult) -> ToolResult:
    """Attach the run's session ID to the converted tool result.

    Keeps the agent's answer as the first content block (and preserves structured
    output for typed agents), adds a trailing ``session: <id>`` text block so any LLM
    caller sees it, and records ``session`` in ``meta`` (and in wrapped primitive
    ``structured_content`` where the output schema permits it).
    """
    from fastmcp.tools.base import ToolResult

    base = tool.convert_result(result.content)
    if not result.session_id:
        return base
    wrap = bool(tool.output_schema and tool.output_schema.get("x-fastmcp-wrap-result"))
    structured = (
        {**base.structured_content, "session": result.session_id}
        if wrap and base.structured_content is not None
        else base.structured_content
    )
    content: list[types.ContentBlock] = [
        *base.content,
        types.TextContent(type="text", text=f"session: {result.session_id}"),
    ]
    meta = {**(base.meta or {}), "session": result.session_id}
    return ToolResult(content=content, structured_content=structured, meta=meta)


def auth_provider(config: MCPAuthConfig) -> AuthProvider:
    """Fastmcp's auth provider for serve-mcp's ``auth`` settings."""
    from fastmcp.server.auth import RemoteAuthProvider
    from fastmcp.server.auth.providers.jwt import JWTVerifier, StaticTokenVerifier
    from pydantic import AnyHttpUrl

    from agentpool.utils.env_refs import expand_env_refs
    from agentpool_config.pool_server import MCPJWTAuthConfig, MCPTokenAuthConfig

    match config:
        case MCPTokenAuthConfig(tokens=tokens):
            values = {name: token.get_secret_value() for name, token in tokens.items()}
            resolved = expand_env_refs(values)
            if empty := [name for name, token in resolved.items() if not token]:
                raise ValueError(f"Empty token for {', '.join(empty)}")
            known = {token: {"client_id": name, "scopes": []} for name, token in resolved.items()}
            return StaticTokenVerifier(tokens=known)
        case MCPJWTAuthConfig() as jwt:
            verifier = JWTVerifier(
                public_key=jwt.public_key,
                jwks_uri=jwt.jwks_uri,
                issuer=jwt.issuer,
                audience=jwt.audience,
                algorithm=jwt.algorithm,
                required_scopes=jwt.required_scopes or None,
                base_url=jwt.base_url,
            )
            if not jwt.authorization_servers:
                return verifier
            assert jwt.base_url is not None  # Checked by the config
            return RemoteAuthProvider(
                token_verifier=verifier,
                authorization_servers=[AnyHttpUrl(url) for url in jwt.authorization_servers],
                base_url=jwt.base_url,
                scopes_supported=jwt.required_scopes or None,
            )
        case _ as unreachable:
            assert_never(unreachable)
