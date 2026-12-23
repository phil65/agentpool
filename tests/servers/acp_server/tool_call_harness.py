"""Generic tool call test harness for snapshot testing ACP v1 wire notifications.

Runs the v2-core ``AgentPoolACPAgent`` behind ``aclientp.router.RoutedAgentConnection``
and connects an ACP v1 ``ClientSideConnection`` so snapshots capture the exact v1 wire
format emitted through ``aclientp.v1_adapter``.
"""

from dataclasses import dataclass, field
import re
import tempfile
from typing import TYPE_CHECKING, Any

from aclientp.client.connection import ClientSideConnection
from aclientp.client.implementations import HeadlessACPClient
from aclientp.router import RoutedAgentConnection
from aclientp.schema import (
    InitializeRequest,
    NewSessionRequest,
    PromptRequest,
    TextContentBlock,
)
import anyio
from anyio.abc import ByteReceiveStream, ByteSendStream
from exxec import MockExecutionEnvironment

from agentpool import AgentsManifest
from agentpool.delegation import AgentPool
from agentpool.models.agents import NativeAgentConfig
from agentpool_config.model_configs import TestModelConfig
from agentpool_server.acp_server.acp_agent import AgentPoolACPAgent


if TYPE_CHECKING:
    from collections.abc import Sequence

    from aclientp.schema import SessionNotification
    from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream

    from agentpool_config import AnyToolConfig
    from agentpool_config.mcp_server import MCPServerConfig


class _Reader(ByteReceiveStream):
    def __init__(self, stream: MemoryObjectReceiveStream[bytes]) -> None:
        self._stream = stream

    async def receive(self, max_bytes: int = 65536) -> bytes:
        try:
            return await self._stream.receive()
        except anyio.ClosedResourceError as exc:
            raise anyio.EndOfStream from exc

    async def aclose(self) -> None:
        await self._stream.aclose()


class _Writer(ByteSendStream):
    def __init__(self, stream: MemoryObjectSendStream[bytes]) -> None:
        self._stream = stream

    async def send(self, item: bytes) -> None:
        await self._stream.send(item)

    async def aclose(self) -> None:
        await self._stream.aclose()


class RecordingACPClient(HeadlessACPClient):
    """HeadlessACPClient that records v1 wire-format session updates."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.wire_messages: list[dict[str, Any]] = []

    async def session_update(self, params: SessionNotification) -> None:
        """Capture wire format before delegating to parent."""
        dumped = params.model_dump(by_alias=True, exclude_none=True)
        update = dumped.get("update", {})
        if isinstance(output := update.get("rawOutput"), str):  # Measured, varies with the load
            output = re.sub(r"Execution time: [\d.]+s", "Execution time: Xs", output)
            update["rawOutput"] = output
        update_type = update.get("sessionUpdate", "unknown")
        self.wire_messages.append({"type": update_type, "payload": update})
        await super().session_update(params)

    def clear(self) -> None:
        """Clear recorded wire messages."""
        self.wire_messages.clear()

    def get_tool_call_messages(self) -> list[dict[str, Any]]:
        """Get only tool call related messages."""
        return [
            msg for msg in self.wire_messages if msg["type"] in ("tool_call", "tool_call_update")
        ]

    def get_all_messages(self) -> list[dict[str, Any]]:
        """Get all recorded messages."""
        return self.wire_messages.copy()


@dataclass
class ToolCallTestHarness:
    """Generic test harness for tool call snapshot testing.

    Connects a v1 client over in-memory streams to ``RoutedAgentConnection(v2=...)``
    so tool calls flow through ``AgentPoolACPAgent`` (v2) and ``aclientp.v1_adapter``.
    """

    mock_env: MockExecutionEnvironment = field(
        default_factory=lambda: MockExecutionEnvironment(deterministic_ids=True)
    )
    client: RecordingACPClient = field(
        default_factory=lambda: RecordingACPClient(
            allow_file_operations=True,
            auto_grant_permissions=True,
        )
    )
    session_id: str = "tool-call-test-session"

    async def _run(
        self,
        manifest: AgentsManifest,
        prompt: str,
    ) -> list[dict[str, Any]]:
        async with AgentPool(manifest) as pool:
            agent = pool.all_agents["harness_test_agent"]
            to_agent_send, to_agent_recv = anyio.create_memory_object_stream[bytes](256)
            to_client_send, to_client_recv = anyio.create_memory_object_stream[bytes](256)
            handler_holder: list[AgentPoolACPAgent] = []

            def factory(conn: Any) -> AgentPoolACPAgent:
                handler = AgentPoolACPAgent(conn, default_agent=agent, load_skills=False)
                handler_holder.append(handler)
                return handler

            agent_conn = RoutedAgentConnection(
                _Writer(to_client_send),
                _Reader(to_agent_recv),
                v2=factory,
            )
            client_conn = ClientSideConnection(
                lambda _agent: self.client,
                _Writer(to_agent_send),
                _Reader(to_client_recv),
            )
            try:
                await client_conn.initialize(InitializeRequest(protocol_version=1))
                created = await client_conn.new_session(
                    NewSessionRequest(cwd=tempfile.gettempdir(), mcp_servers=[])
                )
                handler = handler_holder[0]
                session = handler.session_manager.get_session(created.session_id)
                assert session is not None
                session.env = self.mock_env
                self.client.clear()
                await client_conn.prompt(
                    PromptRequest(
                        session_id=created.session_id,
                        prompt=[TextContentBlock(text=prompt)],
                    )
                )
                return self.client.get_tool_call_messages()
            finally:
                await client_conn.close()
                await agent_conn.close()

    async def execute_tool(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        tools: Sequence[AnyToolConfig | str] | None = None,
        mcp_servers: list[MCPServerConfig] | None = None,
        prompt: str = "Execute the tool",
    ) -> list[dict[str, Any]]:
        """Execute a tool and return the captured v1 tool call messages."""
        model_config = TestModelConfig(call_tools=[tool_name], tool_args={tool_name: tool_args})
        agent_config = NativeAgentConfig(
            name="harness_test_agent",
            model=model_config,
            tools=tools or [],
            mcp_servers=mcp_servers or [],
        )
        manifest = AgentsManifest(agents={"harness_test_agent": agent_config})
        return await self._run(manifest, prompt)

    async def execute_tools(
        self,
        tool_calls: dict[str, dict[str, Any]],
        tools: Sequence[AnyToolConfig | str] | None = None,
        prompt: str = "Execute the tools",
    ) -> list[dict[str, Any]]:
        """Execute multiple tools and return the captured v1 tool call messages."""
        tool_names = list(tool_calls.keys())
        model_config = TestModelConfig(call_tools=tool_names, tool_args=tool_calls)
        agent_config = NativeAgentConfig(
            name="harness_test_agent",
            model=model_config,
            tools=tools or [],
        )
        manifest = AgentsManifest(agents={"harness_test_agent": agent_config})
        return await self._run(manifest, prompt)
