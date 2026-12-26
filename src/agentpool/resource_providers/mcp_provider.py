"""Tool management for AgentPool."""

import asyncio
from contextlib import AsyncExitStack
from contextvars import Context
from dataclasses import dataclass
import time
from typing import TYPE_CHECKING, Any, Self, assert_never

from agentpool.common_types import MCPServerStatus
from agentpool.log import get_logger
from agentpool.resource_providers import ResourceProvider
from agentpool.resource_providers.resource_info import ResourceInfo


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from types import TracebackType
    from typing import Literal

    from fastmcp.client.transports import ClientTransport
    from mcp.types import ResourceTemplate

    from agentpool.mcp_server import MCPClient
    from agentpool.mcp_server.skills_fs import MCPSkillsFileSystem
    from agentpool.prompts.prompts import MCPClientPrompt
    from agentpool.skills.skill import Skill
    from agentpool.tools.base import FunctionTool, Tool
    from agentpool_config.mcp_server import AnyMCPServerConfig


logger = get_logger(__name__)

MAX_DELAY = 300.0
"""Longest time between two attempts to reach a server that fails, in seconds."""
STABLE = 60.0
"""A connection that has lasted this long (seconds) is no sign of a server that keeps failing."""
WAIT = 5.0
"""Who needs a server that is about to be connected again waits, if it is due within (seconds)."""


@dataclass
class _Backoff:
    """When to try again something that fails: later each time, the slower it fails the later."""

    delay: float = 0.0
    """Seconds between the last failure and the next attempt."""
    due: float = 0.0

    def failed(self, started: float) -> None:
        now = time.monotonic()
        self.delay = min(max(2 * self.delay, 10 * (now - started), 0.5), MAX_DELAY)
        self.due = now + self.delay


class MCPResourceProvider(ResourceProvider):
    """Resource provider for a single MCP server."""

    kind = "mcp"

    def __init__(
        self,
        server: AnyMCPServerConfig | str,
        name: str = "mcp",
        owner: str | None = None,
        source: Literal["pool", "node"] = "node",
        transport: ClientTransport | None = None,
    ) -> None:
        """Create a provider for ``server`` (connected on entering it).

        Args:
            server: The server's config, or a command / URL
            name: Name of the provider
            owner: Who owns it
            source: Whether the pool or a node configured it
            transport: The connection, for a server whose config doesn't describe one
                (an MCP-over-ACP server: the session's ACP connection)
        """
        from agentpool_config.mcp_server import BaseMCPServerConfig

        super().__init__(name, owner=owner)
        self.server = BaseMCPServerConfig.from_string(server) if isinstance(server, str) else server
        self.source = source
        self.transport = transport
        self.exit_stack = AsyncExitStack()

        self._saved_enabled_states: dict[str, bool] = {}
        self._tools_cache: list[FunctionTool] | None = None
        self._prompts_cache: list[MCPClientPrompt] | None = None
        self._resources_cache: list[ResourceInfo] | None = None
        self._skills_cache: list[Skill] | None = None
        self._skills_used = False
        self._skills_fs: MCPSkillsFileSystem | None = None
        self.enabled = True
        """Whether the server is used: a disabled one is disconnected and offers nothing."""
        self._error: str | None = None
        """Why there is no connection, or no list of tools, if there should be."""
        self._lifecycle = asyncio.Lock()
        self._in_use = False
        """Whether to connect again if the connection is lost: entered and not left."""
        self._connecting = _Backoff()
        self._connected_at = 0.0
        self._recovery: asyncio.Task[None] | None = None
        """Connects again, until it works."""
        self._attempted = asyncio.Event()
        """Set when the recovery has made its first attempt (or makes it much later)."""
        self._listing: dict[str, _Backoff] = {}
        """Lists the server failed to send."""
        self.client = self._create_client()

    def _create_client(self, *, oauth_fallback: bool = False) -> MCPClient:
        from agentpool.mcp_server import MCPClient

        return MCPClient(
            config=self.server,
            tool_change_callback=self._on_tools_changed,
            prompt_change_callback=self._on_prompts_changed,
            resource_change_callback=self._on_resources_changed,
            oauth_fallback=oauth_fallback,
            transport=self.transport,
            lost_callback=self._recover,
        )

    async def reconnect(self) -> None:
        """Drop the connection and connect again with a fresh client (enables the server).

        Users then see the server's tools, prompts and resources as they are now.
        Someone asked for this connection, so a HTTP/SSE server refusing the
        configured auth may be retried with (interactive) OAuth.

        Raises:
            Exception: If the server can't be reached (its status then says why)
        """
        await self._stop_recovery()
        try:
            async with self._lifecycle:
                self.enabled = self._in_use = True
                await self._connect(oauth_fallback=True)
        finally:
            await self._announce_changes()

    async def _connect(self, *, oauth_fallback: bool = False) -> None:
        """Replace the connection by a new one."""
        await self._close()
        self.client = self._create_client(oauth_fallback=oauth_fallback)
        try:
            await self.exit_stack.enter_async_context(self.client)
        except Exception as e:
            self._error = str(e) or type(e).__name__
            raise
        self._error = None
        self._listing.clear()
        self._connected_at = time.monotonic()

    def retry_later(self) -> None:
        """Go on trying to connect a server that couldn't be reached on entering."""
        self._in_use = True
        self._recover()

    def _recover(self) -> None:
        """Connect again in the background: the connection is lost."""
        if not (self._in_use and self.enabled) or self._recovery is not None:
            return
        if self._connected_at and time.monotonic() - self._connected_at > STABLE:
            self._connecting = _Backoff()
        self._error = self._error or "Connection closed"
        self._attempted.clear()
        # Not in the context of the turn that noticed it
        self._recovery = asyncio.create_task(
            self._connect_until_it_works(), name=f"{self.name}-reconnect", context=Context()
        )

    async def _connect_until_it_works(self) -> None:
        backoff = self._connecting
        while not self.client.connected:
            if backoff.delay > WAIT:
                self._attempted.set()
            await asyncio.sleep(backoff.delay)
            started = time.monotonic()
            async with self._lifecycle:
                try:
                    await self._connect()
                except Exception:  # noqa: BLE001
                    logger.warning(
                        "Failed to connect MCP server again", server=self.name, error=self._error
                    )
                # Also after a success: a server that ends at once isn't started all the time
                backoff.failed(started)
            if self.client.connected:
                self._recovery = None
                logger.info("Connected MCP server again", server=self.name)
            first = not self._attempted.is_set()
            self._attempted.set()
            if first or self.client.connected:  # What it offers is gone, or back
                try:
                    await self._announce_changes()
                except Exception:  # Of a subscriber: must not end the attempts
                    logger.exception("Failed to announce MCP changes", server=self.name)

    async def _stop_recovery(self) -> None:
        task, self._recovery = self._recovery, None
        self._attempted.set()
        if task is not None and task is not asyncio.current_task():
            task.cancel()
            await asyncio.wait([task])

    async def _ask[T](self, what: str, request: Callable[[MCPClient], Awaitable[T]]) -> T | None:
        """The server's answer, None if there is none now: it is asked again then, not at once.

        If the connection is lost, the server is connected again first.
        """
        backoff = self._listing.setdefault(what, _Backoff())
        for retry in (True, False):
            if not self.client.connected:
                self._recover()
                if self._recovery is not None:
                    await self._attempted.wait()
            if not self.client.connected or time.monotonic() < backoff.due:
                return None
            started = time.monotonic()
            try:
                answer = await request(self.client)
            except Exception as e:  # noqa: BLE001
                logger.warning("MCP server failed to answer", server=self.name, error=str(e))
                if retry and (not self.client.connected or time.monotonic() - started < 1):
                    continue
                backoff.failed(started)
                if what == "tools":
                    self._error = str(e)
                return None
            self._listing.pop(what, None)
            if what == "tools":
                self._error = None
            return answer
        return None

    async def set_enabled(self, enabled: bool) -> None:
        """Enable the server (connecting it if it isn't) or disable it (disconnecting it)."""
        if enabled:
            if not self.enabled or not self.client.connected:
                await self.reconnect()
            return
        await self._stop_recovery()
        async with self._lifecycle:
            if not self.enabled:
                return
            self.enabled = False
            await self._close()
        await self._announce_changes()

    async def _close(self) -> None:
        """Close the current connection (the client and what it holds)."""
        await self.exit_stack.aclose()
        self.exit_stack = AsyncExitStack()
        self._skills_fs = None

    async def _announce_changes(self) -> None:
        """Drop the caches and tell subscribers that everything the server offers changed."""
        await self._on_tools_changed({})
        await self._on_prompts_changed({})
        await self._on_resources_changed({})

    def __repr__(self) -> str:
        return f"MCPResourceProvider({self.server!r}, source={self.source!r})"

    @property
    def transport_type(self) -> Literal["stdio", "http", "sse", "acp"]:
        """Return the type of connection used by the MCP server."""
        from agentpool_config import (
            AcpMCPServerConfig,
            SSEMCPServerConfig,
            StdioMCPServerConfig,
            StreamableHTTPMCPServerConfig,
        )

        match self.client.config:
            case StdioMCPServerConfig():
                return "stdio"
            case StreamableHTTPMCPServerConfig():
                return "http"
            case SSEMCPServerConfig():
                return "sse"
            case AcpMCPServerConfig():
                return "acp"
            case _ as unreachable:
                assert_never(unreachable)

    async def __aenter__(self) -> Self:
        """Connect the server.

        Raises:
            RuntimeError: If it can't be reached (its status then says why)
        """
        started = time.monotonic()
        try:
            await self.exit_stack.enter_async_context(self.client)
        except Exception as e:
            self._error = str(e) or type(e).__name__
            self._connecting.failed(started)
            await self._close()  # Clean up in case of error
            msg = f"Failed to connect MCP server {self.server.client_id!r}: {self._error}"
            raise RuntimeError(msg) from e
        self._error = None
        self._in_use = True
        self._connected_at = time.monotonic()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._in_use = False
        await self._stop_recovery()
        try:
            async with self._lifecycle:
                await self._close()  # The client, and with it the server process
        except Exception as e:
            msg = "Error during MCP provider cleanup"
            logger.exception(msg, exc_info=e)
            raise RuntimeError(msg) from e

    def _drop_tools_cache(self) -> None:
        """Forget the tools, but not which of them are disabled."""
        if self._tools_cache is not None:
            self._saved_enabled_states |= {t.name: t.enabled for t in self._tools_cache}
        self._tools_cache = None

    async def _on_tools_changed(self, _meta: dict[str, Any]) -> None:
        """Callback when tools change on the MCP server."""
        logger.info("MCP tool list changed, refreshing provider cache")
        self._drop_tools_cache()
        # Notify subscribers via signal
        await self.tools_changed.emit(self.create_change_event("tools"))

    async def _on_prompts_changed(self, _meta: dict[str, Any]) -> None:
        """Callback when prompts change on the MCP server."""
        logger.info("MCP prompt list changed, refreshing provider cache")
        self._prompts_cache = None
        # Notify subscribers via signal
        await self.prompts_changed.emit(self.create_change_event("prompts"))

    async def _on_resources_changed(self, _meta: dict[str, Any]) -> None:
        """Callback when resources change on the MCP server."""
        logger.info("MCP resource list changed, refreshing provider cache")
        self._resources_cache = None
        # Notify subscribers via signal
        await self.resources_changed.emit(self.create_change_event("resources"))
        # Skills are served as resources, and the extension defines no skills
        # notification of its own, so a resource change also invalidates skills.
        if self._skills_used:
            self._skills_cache = None
            await self.skills_changed.emit(self.create_change_event("skills"))

    async def refresh_tools_cache(self) -> None:
        """Refresh the tools cache by fetching from client."""
        if not self.enabled:
            self._tools_cache = []
            return
        self._drop_tools_cache()
        tools = await self._ask("tools", lambda client: client.list_tools())
        if tools is None:
            return
        all_tools: list[FunctionTool] = []
        for tool in tools:
            try:
                tool_info = self.client.convert_tool(tool)
                all_tools.append(tool_info)
            except Exception:
                logger.exception("Failed to create MCP tool", name=tool.name)
                continue

        # Restore enabled states from saved states
        for tool_info in all_tools:
            if tool_info.name in self._saved_enabled_states:
                tool_info.enabled = self._saved_enabled_states[tool_info.name]

        self._tools_cache = all_tools
        logger.debug("Refreshed MCP tools cache", num_tools=len(all_tools))

    async def get_tools(self) -> Sequence[Tool]:
        """Get cached tools, refreshing if necessary.

        A server that doesn't answer has none for now, and is asked again later.
        """
        if self._tools_cache is None or (self.enabled and not self.client.connected):
            await self.refresh_tools_cache()

        return self._tools_cache or []

    async def refresh_prompts_cache(self) -> None:
        """Refresh the prompts cache by fetching from client."""
        from agentpool.prompts.prompts import MCPClientPrompt

        if not self.enabled:
            self._prompts_cache = []
            return
        self._prompts_cache = None
        prompts = await self._ask("prompts", lambda client: client.list_prompts())
        if prompts is None:
            return
        all_prompts: list[MCPClientPrompt] = []
        for prompt in prompts:
            try:
                converted = MCPClientPrompt.from_fastmcp(self.client, prompt)
                all_prompts.append(converted)
            except Exception:
                logger.exception("Failed to convert prompt", name=prompt.name)
                continue

        self._prompts_cache = all_prompts
        logger.debug("Refreshed MCP prompts cache", num_prompts=len(all_prompts))

    async def get_prompts(self) -> list[MCPClientPrompt]:  # type: ignore
        """Get cached prompts, refreshing if necessary."""
        if self._prompts_cache is None or (self.enabled and not self.client.connected):
            await self.refresh_prompts_cache()

        return self._prompts_cache or []

    async def refresh_resources_cache(self) -> None:
        """Refresh the resources cache by fetching from client."""
        if not self.enabled:
            self._resources_cache = []
            return
        self._resources_cache = None
        resources = await self._ask("resources", lambda client: client.list_resources())
        if resources is None:
            return
        all_resources: list[ResourceInfo] = []
        for resource in resources:
            try:
                converted = await ResourceInfo.from_mcp_resource(
                    resource,
                    client_name=self.name,
                    reader=self.read_resource,
                )
                all_resources.append(converted)
            except Exception:
                logger.exception("Failed to convert resource", name=resource.name)
                continue

        self._resources_cache = all_resources
        logger.debug("Refreshed MCP resources cache", num_resources=len(all_resources))

    async def get_resources(self) -> list[ResourceInfo]:
        """Get cached resources, refreshing if necessary."""
        if self._resources_cache is None or (self.enabled and not self.client.connected):
            await self.refresh_resources_cache()

        return self._resources_cache or []

    async def read_resource(self, uri: str) -> list[str]:
        """Read resource content by URI.

        Args:
            uri: URI of the resource to read

        Returns:
            List of text contents from the resource

        Raises:
            RuntimeError: If resource cannot be read
        """
        from mcp.types import BlobResourceContents, TextResourceContents

        result: list[str] = []
        for content in await self.client.read_resource(uri):
            match content:
                case TextResourceContents(text=text):
                    result.append(text)
                case BlobResourceContents(blob=blob_data):
                    result.append(f"[Binary data: {len(blob_data)} bytes]")
        return result

    @property
    def skill_namespace(self) -> str:
        """Prefix the skills tools address this server's skills by.

        The configured server name, else the name the server reports, else the
        configuration's client ID.
        """
        return self.server.name or self.client.server_name or self.server.client_id

    async def refresh_skills_cache(self) -> None:
        """Refresh the skills cache from the server's ``skills/list``.

        No skill file is read: each skill is built from its entry's frontmatter,
        and its files are read on demand through a verifying filesystem.
        """
        from agentpool.mcp_server.skills_fs import MCPSkillsFileSystem
        from agentpool.skills.skill import Skill

        if not self.enabled:
            self._skills_cache = []
            return
        self._skills_cache = None
        entries = await self._ask("skills", lambda client: client.list_skills())
        if entries is None:
            return
        if self._skills_fs is None:
            self._skills_fs = MCPSkillsFileSystem(self.client)
        accepted = self._skills_fs.set_entries(entries)
        skills: list[Skill] = []
        for root, entry in accepted.items():
            try:
                skill = Skill.from_frontmatter(
                    self._skills_fs.get_upath(root),
                    entry.frontmatter.root,
                    server=self.skill_namespace,
                    agent_accessible=False,
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("Skipping invalid MCP skill", uri=entry.uri, error=str(e))
                continue
            # The Skills extension forbids honouring allowed-tools from MCP skills
            # without explicit user approval, which AgentPool has no flow for.
            skill.allowed_tools = None
            skills.append(skill)
        self._skills_cache = skills
        logger.debug("Refreshed MCP skills cache", server=self.name, num_skills=len(skills))

    async def get_skills(self) -> list[Skill]:
        """Get cached skills, refreshing if necessary."""
        self._skills_used = True
        if self._skills_cache is None or (self.enabled and not self.client.connected):
            await self.refresh_skills_cache()
        return self._skills_cache or []

    async def get_skill_instructions(self, skill_name: str) -> str:
        """Get full instructions for one of this server's skills.

        Args:
            skill_name: Name of the skill (without the server prefix)

        Raises:
            KeyError: If the server publishes no such skill
        """
        for skill in await self.get_skills():
            if skill.name == skill_name:
                return await skill.load_instructions()
        raise KeyError(f"Skill {skill_name!r} not found")

    async def list_resource_templates(self) -> list[ResourceTemplate]:
        """Get available resource templates from the MCP server.

        Resource templates define URI patterns with placeholders that can be
        expanded into concrete resource URIs. For example:
        - Template: "file:///{path}" with path="config.json"
        - Expands to: "file:///config.json"

        TODO: Decide on integration strategy:
        - Option 1: Templates as separate concept with expand() -> ResourceInfo
        - Option 2: Unified ResourceInfo with is_template flag and read(**kwargs)
        - Option 3: ResourceTemplateInfo class that produces ResourceInfo

        Returns:
            List of ResourceTemplate objects from the server
        """
        if not self.enabled:
            return []
        try:
            return await self.client.list_resource_templates()
        except Exception:
            logger.exception("Failed to list resource templates")
            return []

    def get_status(self) -> MCPServerStatus:
        """Connection status of this MCP server.

        ``disabled`` (switched off), ``failed`` with the error of the connection or of the
        list of tools, ``connected``, or ``disconnected``.
        """
        transport = self.transport_type
        if not self.enabled:
            return MCPServerStatus(name=self.name, status="disabled", server_type=transport)
        if self._error is not None:
            return MCPServerStatus(
                name=self.name, status="failed", error=self._error, server_type=transport
            )
        if self.client.connected:
            return MCPServerStatus(name=self.name, status="connected", server_type=transport)
        return MCPServerStatus(name=self.name, status="disconnected", server_type=transport)


if __name__ == "__main__":
    import anyio

    cfg = "uv run /home/phil65/dev/oss/agentpool/tests/mcp_server/server.py"

    async def main() -> None:
        manager = MCPResourceProvider(cfg)
        async with manager:
            prompts = await manager.get_prompts()
            print(f"Found prompts: {prompts}")

            # Test static prompt (no arguments)
            static_prompt = next(p for p in prompts if p.name == "static_prompt")
            print(f"\n--- Testing static prompt: {static_prompt} ---")
            components = await static_prompt.get_components()
            assert components, "No prompt components found"
            print(f"Found {len(components)} prompt components:")
            for i, component in enumerate(components):
                comp_type = type(component).__name__
                print(f"  {i + 1}. {comp_type}: {component.content}")

            # Test dynamic prompt (with arguments)
            dynamic_prompt = next(p for p in prompts if p.name == "dynamic_prompt")
            print(f"\n--- Testing dynamic prompt: {dynamic_prompt} ---")
            components = await dynamic_prompt.get_components(
                arguments={"some_arg": "Hello, world!"}
            )
            assert components, "No prompt components found"
            print(f"Found {len(components)} prompt components:")
            for i, component in enumerate(components):
                comp_type = type(component).__name__
                print(f"  {i + 1}. {comp_type}: {component.content}")

    anyio.run(main)
