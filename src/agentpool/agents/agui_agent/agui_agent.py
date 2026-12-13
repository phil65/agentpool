"""AG-UI remote agent implementation.

This module provides a MessageNode adapter that connects to remote AG-UI protocol servers,
enabling remote agent execution with streaming support.

Supports client-side tool execution: tools can be defined locally and sent to the
remote AG-UI agent. When the agent requests tool execution, the tools are executed
locally and results sent back.
"""

import asyncio
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Self, cast
from uuid import uuid4

from anyenv.processes import hard_kill
import anyio
import httpx2
from pydantic_ai import RunUsage

from agentpool.agents.agui_agent.helpers import execute_tool_call
from agentpool.agents.agui_agent.history import (
    THREAD_METADATA_KEY,
    ThreadRecord,
    open_thread,
    unanswered,
)
from agentpool.agents.agui_agent.interrupts import answer_interrupt
from agentpool.agents.agui_agent.run import RemoteRun
from agentpool.agents.agui_agent.translator import EventTranslator, parse_arguments
from agentpool.agents.base_agent import BaseAgent
from agentpool.agents.capabilities import AgentCapabilities
from agentpool.agents.events import (
    RunErrorEvent,
    RunStartedEvent,
    StreamCompleteEvent,
    ToolCallCompleteEvent,
)
from agentpool.agents.events.reconstructor import MessageReconstructor
from agentpool.agents.exceptions import (
    AgentNotInitializedError,
    OperationNotAllowedError,
    UnknownModeError,
)
from agentpool.log import get_logger
from agentpool.mcp_server.tool_bridge import ToolManagerBridge
from agentpool.messaging import ChatMessage
from agentpool.messaging.messages import TokenCost
from agentpool.tools import ToolManager
from agentpool.utils.subprocess_utils import start_process
from agentpool.utils.token_breakdown import calculate_usage_from_parts


if TYPE_CHECKING:
    from asyncio.subprocess import Process
    from collections.abc import AsyncGenerator, AsyncIterator, Sequence
    from types import TracebackType

    from ag_ui.core import Event, RunAgentInput, TokenUsage, ToolCall
    from exxec import ExecutionEnvironment
    from pydantic_ai import FinishReason, UserContent
    from slashed import BaseCommand

    from agentpool.agents.agui_agent.run import RunFailure
    from agentpool.agents.agui_agent.thread import Thread
    from agentpool.agents.context import AgentContext
    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.agents.modes import ModeCategory
    from agentpool.common_types import AnyEventHandlerType, StrPath, ToolType
    from agentpool.delegation import AgentPool
    from agentpool.hooks import AgentHooks
    from agentpool.llm.model_info import ModelInfo
    from agentpool.messaging import MessageHistory
    from agentpool.models.agui_agents import AGUIAgentConfig
    from agentpool.sessions import Session, SessionData
    from agentpool.tools import Tool
    from agentpool.ui.base import InputProvider
    from agentpool_config.events import EventConfig
    from agentpool_config.mcp_server import MCPServerConfig
    from agentpool_config.nodes import ToolConfirmationMode


logger = get_logger(__name__)


def get_client(headers: dict[str, str], timeout: float) -> httpx2.AsyncClient:
    headers = {**headers, "Accept": "text/event-stream", "Content-Type": "application/json"}
    return httpx2.AsyncClient(timeout=httpx2.Timeout(timeout), headers=headers)


@dataclass
class _RemoteTurn:
    """What a turn's runs have brought so far."""

    agent_name: str
    record: ThreadRecord
    reconstructor: MessageReconstructor
    failure: RunFailure | None = None
    reported_usage: list[TokenUsage] = field(default_factory=list)
    translator: EventTranslator = field(init=False)

    def __post_init__(self) -> None:
        self.translator = EventTranslator(self.agent_name, self.record.thread)

    @property
    def content(self) -> str:
        """The reply's text: as streamed, or as the agent restated it (a snapshot)."""
        if not self.record.thread.restated:
            return self.reconstructor.text_content
        return "\n\n".join(self.translator.shown_texts())

    def usage(
        self, prompts: Sequence[UserContent]
    ) -> tuple[RunUsage, TokenCost | None, str | None]:
        """Usage, cost and model: what the agent reported, else an estimate from the text."""
        if not self.reported_usage:
            usage, cost = calculate_usage_from_parts(
                input_parts=prompts,
                response_parts=self.reconstructor.all_response_parts,
                text_content=self.reconstructor.text_content,
            )
            return usage, cost, None
        total, costs = RunUsage(), list[TokenCost | None]()
        for entry in self.reported_usage:
            part = RunUsage(
                input_tokens=entry.input_tokens or 0,
                output_tokens=entry.output_tokens or 0,
                cache_read_tokens=entry.cached_input_tokens or 0,
                cache_write_tokens=entry.cache_write_input_tokens or 0,
                output_reasoning_tokens=entry.reasoning_tokens or 0,
            )
            total.incr(part)
            if entry.model is not None:
                costs.append(TokenCost.from_usage(part, entry.model, entry.provider))
        model = next((e.model for e in reversed(self.reported_usage) if e.model), None)
        return total, TokenCost.total(costs), model


class AGUIAgent[TDeps = None](BaseAgent[TDeps, str]):
    """Agent backed by a remote AG-UI protocol server.

    Connects to AG-UI compatible endpoints via HTTP/SSE and provides the same
    interface as native agents, enabling composition with other nodes via
    connections, teams, etc.

    The agent manages:
    - HTTP client lifecycle (create on enter, close on exit)
    - AG-UI protocol communication via SSE streams
    - Event conversion to native agentpool events
    - Message accumulation and final response generation
    - Client-side tool execution (tools defined locally, executed when requested)
    - The conversation as the protocol wants it (messages with their ids, shared state)

    Client-Side Tools:
        Tools can be registered with this agent and sent to the remote AG-UI server.
        When the server requests a tool call, the tool is executed locally and the
        result is sent back. This enables human-in-the-loop workflows and local
        capability exposure to remote agents.

    Interrupts:
        When the agent stops to ask (an approval, input), the question goes to the input
        provider and the answer back to the agent, which goes on within the same turn.
    """

    AGENT_TYPE: ClassVar = "agui"
    CAPABILITIES: ClassVar[AgentCapabilities] = AgentCapabilities(
        multimodal_input=True,
        native_fork=True,  # Each request brings the whole conversation: a fork is a new thread
        concurrent_sessions=True,  # A thread per session over one client
    )

    def __init__(
        self,
        endpoint: str,
        *,
        deps_type: type[TDeps] | None = None,
        name: str = "agui-agent",
        description: str | None = None,
        display_name: str | None = None,
        timeout: float = 60.0,
        headers: dict[str, str] | None = None,
        startup_command: str | None = None,
        startup_delay: float = 0.0,
        startup_timeout: float = 30.0,
        tools: Sequence[ToolType] | None = None,
        mcp_servers: Sequence[str | MCPServerConfig] | None = None,
        env: ExecutionEnvironment | StrPath | None = None,
        agent_pool: AgentPool[Any] | None = None,
        enable_logging: bool = True,
        event_configs: Sequence[EventConfig] | None = None,
        input_provider: InputProvider | None = None,
        event_handlers: Sequence[AnyEventHandlerType] | None = None,
        tool_confirmation_mode: ToolConfirmationMode = "per_tool",
        commands: Sequence[BaseCommand] | None = None,
        hooks: AgentHooks | None = None,
    ) -> None:
        """Initialize AG-UI agent client.

        Args:
            endpoint: HTTP endpoint for the AG-UI agent
            deps_type: Type of dependencies to use
            name: Agent name for identification
            description: Agent description
            display_name: Human-readable display name
            timeout: Request timeout in seconds
            headers: Additional HTTP headers
            startup_command: Optional shell command to start server automatically.
                           Useful for testing - server lifecycle is managed by the agent.
                           Example: "agentpool serve-agui config.yml"
            startup_delay: Extra seconds to wait after starting the server (default: 0)
            startup_timeout: Seconds to wait until the server accepts connections on the
                endpoint's host and port (default: 30)
            tools: Tools to expose to the remote agent (executed locally when called)
            mcp_servers: MCP servers to connect
            env: Execution environment
            agent_pool: Agent pool for multi-agent coordination
            enable_logging: Whether to enable database logging
            input_provider: Provider for user input/confirmations
            event_configs: Event trigger configurations
            event_handlers: Sequence of event handlers to register
            tool_confirmation_mode: Tool confirmation mode for local tool execution
            commands: Slash commands
            hooks: Agent hooks for pre/post tool execution
        """
        super().__init__(
            name=name,
            description=description,
            display_name=display_name,
            mcp_servers=mcp_servers,
            deps_type=deps_type,
            env=env,
            agent_pool=agent_pool,
            enable_logging=enable_logging,
            event_configs=event_configs,
            event_handlers=event_handlers,
            input_provider=input_provider,
            commands=commands,
            hooks=hooks,
        )
        # Tool confirmation mode for local tool execution
        self.tool_confirmation_mode: ToolConfirmationMode = tool_confirmation_mode
        # AG-UI specific configuration
        self.endpoint = endpoint
        self.timeout = timeout
        self.headers = headers or {}
        # Startup command configuration
        self._startup_command = startup_command
        self._startup_delay = startup_delay
        self._startup_timeout = startup_timeout
        self._startup_process: Process | None = None
        # Client state
        self._client: httpx2.AsyncClient | None = None
        self._sdk_session_id = None
        # Override tools with provided tools
        self.tools = ToolManager(tools)
        self._tool_bridge = ToolManagerBridge(node=self)  # Runs them (it is not served)

    @classmethod
    def from_config(
        cls,
        config: AGUIAgentConfig,
        *,
        event_handlers: Sequence[AnyEventHandlerType] | None = None,
        input_provider: InputProvider | None = None,
        agent_pool: AgentPool[Any] | None = None,
        deps_type: type[TDeps] | None = None,
    ) -> Self:
        """Create an AGUIAgent from a config object."""
        # Merge config-level handlers with provided handlers
        config_handlers = config.get_event_handlers()
        merged_handlers: list[AnyEventHandlerType] = [*config_handlers, *(event_handlers or [])]
        return cls(
            endpoint=config.endpoint,
            name=config.name or "agui-agent",
            deps_type=deps_type,
            description=config.description,
            display_name=config.display_name,
            event_handlers=merged_handlers or None,
            env=config.get_execution_environment(),
            timeout=config.timeout,
            input_provider=input_provider,
            headers=config.get_headers(),
            startup_command=config.startup_command,
            startup_delay=config.startup_delay,
            startup_timeout=config.startup_timeout,
            tools=[tool_config.get_tool() for tool_config in config.tools],
            mcp_servers=config.mcp_servers,
            agent_pool=agent_pool,
            tool_confirmation_mode=config.requires_tool_confirmation,
            hooks=config.hooks.get_agent_hooks(),
            event_configs=list(config.triggers),
        )

    async def __aenter__(self) -> Self:
        """Enter async context - initialize client and base resources."""
        await super().__aenter__()
        self._client = get_client(self.headers, self.timeout)
        self._sdk_session_id = self.session_id
        if self._startup_command:  # Start server if startup command is provided
            self._startup_process = await start_process(
                self._startup_command,
                self._startup_delay,
                ready_address=_endpoint_address(self.endpoint),
                startup_timeout=self._startup_timeout,
            )
        self.log.debug("AG-UI client initialized", endpoint=self.endpoint)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit async context - cleanup client and base resources."""
        if self._client:
            await self._client.aclose()
            self._client = None
        self._sdk_session_id = None
        if self._startup_process:  # Stop server if we started it
            if not self._startup_process:
                return

            self.log.info("Stopping AG-UI server")
            try:
                await hard_kill(self._startup_process)  # Use cross-platform hard kill helper
            except Exception:  # Log but don't fail if kill has issues
                self.log.exception("Error during process termination")
            finally:
                self._startup_process = None
                self.log.info("AG-UI server stopped")
        self.log.debug("AG-UI client closed")
        await super().__aexit__(exc_type, exc_val, exc_tb)

    async def set_tool_confirmation_mode(self, mode: str) -> None:
        """Set the tool confirmation mode for local tool execution.

        Args:
            mode: Tool confirmation mode (always, never, per_tool)

        Raises:
            ValueError: If mode is not a valid ToolConfirmationMode
        """
        from agentpool_config.nodes import ToolConfirmationMode

        valid_modes: set[str] = {"always", "never", "per_tool"}
        if mode not in valid_modes:
            raise UnknownModeError(mode, list(valid_modes))
        self.tool_confirmation_mode = cast(ToolConfirmationMode, mode)
        self.log.info("Tool confirmation mode changed", mode=mode)

    async def _interrupt(self) -> None:
        """Cancel the current stream task."""
        if self._current_stream_task and not self._current_stream_task.done():
            self._current_stream_task.cancel()

    async def _stream_events(
        self,
        prompts: list[UserContent],
        *,
        user_msg: ChatMessage[Any],
        message_history: MessageHistory,
        effective_parent_id: str | None,
        message_id: str | None = None,
        session_id: str | None = None,
        parent_id: str | None = None,
        input_provider: InputProvider | None = None,
        deps: TDeps | None = None,
        store_history: bool = True,
    ) -> AsyncIterator[RichAgentStreamEvent[str]]:
        """Stream a turn: one run, and one more for each round of answers the agent needs.

        A run ends when the agent calls tools of ours or asks something (an interrupt):
        the next one brings the results. Nothing a run asked for is done unless it ended
        properly: a failed, cancelled or cut-off run leaves its calls unanswered.
        """
        from ag_ui.core import UserMessage

        from agentpool.agents.agui_agent.agui_converters import to_agui_content

        if not self._client:
            raise AgentNotInitializedError
        run_session_id = session_id or self._acting_session_id
        assert run_session_id is not None  # Initialized by BaseAgent.run_stream()
        # The AG-UI thread of the session acting: its pool session ID by default
        thread_id = self._sdk_session_id or run_session_id
        self._sdk_session_id = thread_id
        turn_id = str(uuid4())
        yield RunStartedEvent(session_id=run_session_id, run_id=turn_id, agent_name=self.name)

        record = open_thread(message_history.get_history())
        content = to_agui_content(prompts)
        record.thread.messages.append(UserMessage(id=user_msg.message_id, content=content))
        turn = _RemoteTurn(self.name, record, MessageReconstructor(initial_prompts=prompts))
        context = self.get_context(data=deps, input_provider=input_provider)
        tools = {tool.name: tool for tool in await self.tools.get_tools(state="enabled")}
        try:
            async for event in self._run_turn(turn, thread_id, tools, context):
                turn.reconstructor.observe(event)
                yield event
        except asyncio.CancelledError:
            self.log.info("Stream cancelled via task cancellation")
            self._cancelled = True
        if turn.failure is not None:
            yield RunErrorEvent(
                message=turn.failure.message,
                code=turn.failure.code,
                run_id=turn_id,
                agent_name=self.name,
            )
        if not self._cancelled:
            async for event in self._drain_event_queue():
                yield event

        finish_reason: FinishReason = "error" if turn.failure is not None else "stop"
        turn.reconstructor.flush(finish_reason=finish_reason)
        usage, cost_info, model_name = turn.usage(prompts)
        final_message = ChatMessage[str](
            content=turn.content,
            role="assistant",
            name=self.name,
            message_id=message_id or str(uuid4()),
            session_id=run_session_id,
            parent_id=user_msg.message_id,
            messages=turn.reconstructor.model_messages,
            metadata={THREAD_METADATA_KEY: record.metadata()},
            model_name=model_name,
            usage=usage,
            cost_info=cost_info,
            finish_reason=finish_reason,
        )
        yield StreamCompleteEvent(message=final_message)  # Post-processing handled by base class

    async def _run_turn(
        self,
        turn: _RemoteTurn,
        thread_id: str,
        tools: dict[str, Tool],
        context: AgentContext[Any],
    ) -> AsyncIterator[RichAgentStreamEvent[Any]]:
        """The turn's runs, until the agent is done (or failed, or the turn was stopped)."""
        from ag_ui.core import (
            PROTOCOL_VERSION,
            RunAgentInput,
            RunStartedEvent as AGUIRunStartedEvent,
        )

        from agentpool.agents.agui_agent.agui_converters import to_agui_tool
        from agentpool.agents.agui_agent.interrupts import abandoned

        record = turn.record
        # Interrupts the last turn left open: the agent is told that nobody answers them
        resume = [abandoned(interrupt_id) for interrupt_id in record.open_interrupts]
        answered_unknown = False
        while not self._cancelled:
            request = RunAgentInput(
                thread_id=thread_id,
                run_id=str(uuid4()),
                protocol_version=PROTOCOL_VERSION,
                state=record.thread.state if record.thread.state is not None else {},
                messages=record.thread.messages,
                tools=[to_agui_tool(tool) for tool in tools.values()],
                context=[],
                forwarded_props={},
                resume=resume or None,
            )
            run = RemoteRun(record.thread)
            async with aclosing(self._stream_run(run, request)) as events:
                async for event in events:
                    if isinstance(event, AGUIRunStartedEvent):  # The agent has the answers
                        record.open_interrupts = {}
                    if self._cancelled:
                        return
                    for native in turn.translator.translate(event):
                        yield native
                    async for queued in self._drain_event_queue():
                        yield queued
            turn.reported_usage.extend(run.usage)
            if run.failure is not None:
                turn.failure = run.failure
                return
            if run.cancelled:  # Stopped on the agent's side: the turn didn't complete
                self._cancelled = True
                return
            pending = run.pending_calls()
            if interrupts := run.interrupts:
                # The calls it asks about are the agent's to make, as are unknown ones
                record.open_interrupts = {i.id: i.tool_call_id for i in interrupts}
                asked = set(record.open_interrupts.values())
                calls = [c for c in pending if c.function.name in tools and c.id not in asked]
            else:
                calls = pending
                if not any(call.function.name in tools for call in calls):
                    # Nothing for us to run. If the agent waits for an answer to them (it
                    # said so), tell it once that we don't have those tools
                    if not calls or not run.named_calls or answered_unknown:
                        return
                    answered_unknown = True
            async for completed in self._answer_calls(calls, tools, context, record.thread):
                yield completed
            resume = []
            for interrupt in interrupts:
                if (
                    self._cancelled
                    or (entry := await answer_interrupt(interrupt, context, record.thread)) is None
                ):
                    self._cancelled = True
                    return
                resume.append(entry)

    async def _stream_run(self, run: RemoteRun, request: RunAgentInput) -> AsyncGenerator[Event]:
        """Send ``request`` and read the run answering it."""
        assert self._client is not None
        data = request.model_dump(mode="json", by_alias=True)
        async with self._client.stream("POST", self.endpoint, json=data) as response:
            try:
                response.raise_for_status()
            except httpx2.HTTPStatusError as e:  # The run never started: say why
                detail = (await response.aread()).decode(errors="replace")[:1000]
                self.log.exception("AG-UI request refused", detail=detail)
                msg = f"{e}\n{detail}" if detail else str(e)
                raise httpx2.HTTPStatusError(msg, request=e.request, response=e.response) from e
            async for event in run.events(response):
                yield event

    async def _answer_calls(
        self,
        calls: Sequence[ToolCall],
        tools: dict[str, Tool],
        context: AgentContext[Any],
        thread: Thread,
    ) -> AsyncIterator[ToolCallCompleteEvent]:
        """Run the calls of our tools, and add every call's result to the thread."""
        for call in calls:
            if self._cancelled:
                return
            name = call.function.name
            if (tool := tools.get(name)) is None:
                result = unanswered(call, f"There is no tool named {name!r}")
            else:
                mode = self.tool_confirmation_mode
                result = await execute_tool_call(
                    tool, call, context, self._tool_bridge, confirmation_mode=mode
                )
            thread.answer(result)
            yield ToolCallCompleteEvent(
                tool_name=name,
                tool_call_id=call.id,
                tool_input=parse_arguments(call) or {},
                tool_result=result.content,
                agent_name=self.name,
                message_id=result.id,
                error=result.error,
            )

    async def _drain_event_queue(self) -> AsyncIterator[RichAgentStreamEvent[Any]]:
        """Drain the event queue and yield events."""
        while not self._event_queue.empty():
            try:
                yield self._event_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def fork_session(
        self,
        *,
        at_message_id: str | None = None,
        session: Session | None = None,
    ) -> Session:
        """Fork ``session`` (or the default session), up to ``at_message_id`` if given.

        The protocol is stateless: the fork is a new thread that starts with our history.
        """
        return await self._fork_history(at_message_id, session)

    @property
    def model_name(self) -> str | None:
        """Get model name (AG-UI doesn't expose this)."""
        return None

    async def set_model(self, model: str) -> None:
        """Set model (no-op for AG-UI as model is controlled by remote server)."""
        # AG-UI agents don't support model selection - the model is
        # determined by the remote server configuration

    async def get_available_models(self) -> list[ModelInfo] | None:
        """Get available models for AG-UI agent.

        AG-UI doesn't expose model information, so returns a placeholder model
        indicating the model is determined by the remote server.

        Returns:
            List with a single placeholder ModelInfo
        """
        from agentpool.llm.model_info import ModelInfo

        return [
            ModelInfo(
                id="server-determined",
                name="Determined by server",
                description="The model is determined by the remote AG-UI server",
            )
        ]

    async def get_modes(self) -> list[ModeCategory]:
        """Get available modes for AG-UI agent (not supported)."""
        return []

    async def _set_mode(self, mode_id: str | bool, category_id: str) -> None:
        """AG-UI doesn't support mode switching."""
        raise OperationNotAllowedError("mode switching (model is controlled by remote server)")

    async def list_sessions(
        self,
        *,
        cwd: str | None = None,
        limit: int | None = None,
    ) -> list[SessionData]:
        """List sessions for AG-UI agent (not supported)."""
        return []

    async def start_new_session(self) -> None:
        """Start a fresh AG-UI thread (derived from the next session ID)."""
        await super().start_new_session()
        self._sdk_session_id = None

    async def load_session(self, session_id: str) -> SessionData | None:
        """Load a session for AG-UI agent. (not supported)."""
        self.log.warning("AG-UI agents do not support session loading", session_id=session_id)
        return None


if __name__ == "__main__":

    async def main() -> None:
        """Example usage."""
        endpoint = "http://localhost:8000/agent/run"
        async with AGUIAgent(endpoint=endpoint, name="test-agent") as agent:
            result = await agent.run("What is 2+2?")
            print(f"Result: {result.content}")
            print("\nStreaming:")
            async for event in agent.run_stream("Tell me a short joke"):
                print(f"Event: {event}")

    anyio.run(main)


def _endpoint_address(endpoint: str) -> tuple[str, int]:
    """Host and port of an HTTP(S) endpoint URL (default ports for the scheme)."""
    from urllib.parse import urlsplit

    url = urlsplit(endpoint)
    port = url.port or (443 if url.scheme == "https" else 80)
    return url.hostname or "localhost", port
