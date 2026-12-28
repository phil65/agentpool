"""ACP v2 output of a session: turns, terminals, cancellable tool calls, child sessions."""

import dataclasses
from typing import TYPE_CHECKING, Any, assert_never
import uuid

from aclientp.schema import v2
from pydantic import MISSING

from agentpool.agents.events import (
    ProcessSignal,
    RunErrorEvent,
    RunStartedEvent,
    SteerInsertedEvent,
    StreamCompleteEvent,
    TextContentItem,
    ToolCallProgressEvent,
)
from agentpool.agents.modes import ConfigOptionChanged, ModeInfo
from agentpool.turns import (
    TurnCancelled,
    TurnCompleted,
    TurnFailed,
    TurnLimitReached,
    TurnRefused,
)
from agentpool.utils.model_capabilities import context_window_of
from agentpool.utils.streams import closing
from agentpool_server.acp_server.converters import given
from agentpool_server.acp_server.event_converter import ACPEventConverter
from agentpool_server.acp_server.v2_tasks import CancellableToolCalls
from agentpool_server.acp_server.v2_terminals import TerminalTracker


if TYPE_CHECKING:
    from collections.abc import Sequence

    from slashed import BaseCommand

    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.turns import TurnOutcome
    from agentpool_server.acp_server.output import (
        AgentStateChange,
        CommandToolKind,
        CommandToolStatus,
    )
    from agentpool_server.acp_server.session import ACPSession
    from agentpool_server.acp_server.v2_subagents import ChildSession, Outgoing


def acp_commands(commands: Sequence[BaseCommand]) -> list[v2.Command]:
    """Slash commands as ACP v2 commands."""
    return [
        v2.Command(
            name=cmd.name,
            description=cmd.description,
            input=v2.TextCommandInput(hint=cmd.usage) if cmd.usage else MISSING,
        )
        for cmd in commands
    ]


def without_terminal_text(event: RichAgentStreamEvent[Any]) -> RichAgentStreamEvent[Any]:
    """``event`` without the text of a process's exit: its output is in the terminal already."""
    match event:
        case ToolCallProgressEvent(process=ProcessSignal(exit_code=int()), items=items):
            items = [i for i in items if not isinstance(i, TextContentItem)]
            return dataclasses.replace(event, items=items)
        case _:
            return event


class V2SessionOutput:
    """``SessionOutput`` for ACP v2 sessions."""

    def __init__(self, session: ACPSession) -> None:
        self._session = session
        self._remote_commands: list[v2.AvailableCommand] = []
        """Commands of nested ACP agents, listed next to the session's."""
        self.terminals = TerminalTracker(cwd=session.cwd)
        self.cancellable = CancellableToolCalls()
        """Tool calls a client may cancel (``tool_call/cancel``): those of stoppable tasks."""
        self._text_message_id: str = str(uuid.uuid4())
        """Message ID used for direct text output (e.g. slash commands) within a turn."""
        self._background: ACPEventConverter | None = None
        """Converter of the events between turns: one per background run.

        Created at a background ``RunStartedEvent`` (or the first event outside a run),
        dropped at its ``StreamCompleteEvent`` and when a turn starts.
        """
        self.run_error: RunErrorEvent | None = None
        """The error that ended the current turn's run: its ``idle`` reports it
        (``-32003`` for a quota limit, else ``-32603``). Backends that report a failed
        turn as an event end their stream normally (Claude Code API errors, Codex,
        T3, OpenCode V2, AG-UI, a nested ACP agent)."""

    def new_turn(self, *, keep_background: bool = False) -> None:
        """Start a new turn: direct text output gets a fresh message ID.

        Args:
            keep_background: A background run goes on, the turn waits for it
        """
        self._text_message_id = str(uuid.uuid4())
        if not keep_background:
            self._background = None
        self.run_error = None

    def _converter(self, **kwargs: Any) -> ACPEventConverter:
        session = self._session
        return ACPEventConverter(
            use_prompt_suggestions=session.supports_prompt_suggestions,
            background_tasks=session.background_tasks,
            **kwargs,
        )

    async def send(self, updates: Sequence[v2.SessionUpdate]) -> None:
        """Send v2 updates on this session."""
        for update in updates:
            await self._session.send_update(update)

    async def send_to(self, outgoing: Outgoing) -> None:
        """Send v2 updates, each under its session (this one or a child of it)."""
        for session_id, update in outgoing:
            await self._session.send_update(update, session_id=session_id)

    async def _resolve_child_context_window(
        self, child: ChildSession, inner: RichAgentStreamEvent[Any]
    ) -> None:
        """Populate ``child.converter.context_window`` so child ``usage_update`` can be emitted."""
        if child.converter.context_window is not None:
            return
        if not child.agent_window_checked:
            child.agent_window_checked = True
            if (agent := self._session.agent_pool.all_agents.get(child.source_name)) is not None:
                child.converter.context_window = await agent.context_window()
        if (
            child.converter.context_window is None
            and isinstance(inner, StreamCompleteEvent)
            and inner.message.model_name
        ):
            child.converter.context_window = context_window_of(inner.message.model_name)

    async def subagents(
        self, event: RichAgentStreamEvent[Any], turn_converter: ACPEventConverter | None = None
    ) -> bool:
        """Show subagent runs as child sessions; True if ``event`` was a subagent's.

        ``turn_converter`` (the running turn's) learns which of its tool calls show a
        child session, so their completion keeps that reference.
        """
        registry = self._session.subagents
        pending = registry.observe(
            self._session.session_id, event, converter=self._converter, cwd=self._session.cwd
        )
        for session_id, update in pending.out:
            if (
                turn_converter is not None
                and session_id == self._session.session_id
                and isinstance(update, v2.ToolCallContentChunk)
            ):
                turn_converter.note_content(update.tool_call_id)
        await self.send_to(pending.out)
        for announced_id in pending.announced:
            registry.mark_announced(announced_id)
        for parent_id in pending.background_changed:
            await self._session.notify_background_changed(parent_id)
        if (child := pending.child) is None or pending.inner is None:
            return False
        await self._resolve_child_context_window(child, pending.inner)
        async with closing(child.converter.convert(pending.inner)) as updates:
            async for update in updates:
                await self._session.send_update(update, session_id=child.session_id)
        if pending.ends is not None:
            was_bg = child.active and child.background
            await self.send_to(registry.finish(child, pending.ends))
            if was_bg:
                await self._session.notify_background_changed(child.parent_id)
        return True

    def turn(self) -> V2TurnOutput:
        return V2TurnOutput(self)

    async def background_event(self, event: RichAgentStreamEvent[Any]) -> None:
        """Show an event the agent emitted between turns (e.g. a background run's).

        All events of a background run go through one converter, like a turn's: its text
        is one message, its tool calls keep their state, its completion reports usage.
        """
        session = self._session
        await self.send(self.terminals.updates(event))
        if isinstance(event, RunStartedEvent):  # A new run: fresh message and tool states
            self._background = None
        if (converter := self._background) is None:
            converter = self._background = self._converter(
                context_window=await session._get_context_window(),
                token_totals=session.token_totals,
            )
        if await self.subagents(event, converter):  # A child session's (not the parent's)
            return
        converter.session_cost = session.total_cost  # Including turns since the run started
        async with closing(converter.convert(without_terminal_text(event))) as updates:
            async for update in updates:
                await session.send_update(update)
        session.total_cost = converter.session_cost
        if isinstance(event, StreamCompleteEvent):  # The run ended
            session.last_usage = converter.last_usage
            self._background = None
        await self.send(self.cancellable.updates(event))  # After tool call's own

    async def state_changed(self, state: AgentStateChange) -> None:
        from agentpool.llm.model_info import ModelInfo

        session = self._session
        match state:
            case ModeInfo(value=mode_id, category_id="mode"):
                # v2 has no current_mode_update: the mode is a config option
                await self.state_changed(ConfigOptionChanged(config_id="mode", value_id=mode_id))
            case ModelInfo(id=model_id):
                config_options = await session.config_options()
                match next(
                    (
                        i
                        for i in config_options
                        if isinstance(i, v2.SelectSessionConfigOption) and i.config_id == "model"
                    ),
                    None,
                ):
                    case v2.SelectSessionConfigOption() as model_opt:
                        model_opt.current_value = model_id
                    case _:
                        pass
                session.log.debug("Forwarding model change as config update", model_id=model_id)
                await session.send_update(v2.ConfigOptionUpdate(config_options=config_options))
            case v2.AvailableCommandsUpdate(available_commands=cmds):
                self._remote_commands = list(cmds)
                await session.send_available_commands_update()
                session.log.debug("Merged and sent commands update to client")
            case ConfigOptionChanged(config_id=config_id, value_id=value_id):
                config_options = await session.config_options()
                for opt in config_options:
                    match opt, value_id:
                        case v2.SelectSessionConfigOption(config_id=cid), str() as value if (
                            cid == config_id
                        ):
                            opt.current_value = value
                            break
                        case v2.BooleanSessionConfigOption(config_id=cid), bool() as flag if (
                            cid == config_id
                        ):
                            opt.current_value = flag
                            break
                session.log.debug("Config option change", config_id=config_id, value_id=value_id)
                await session.send_update(v2.ConfigOptionUpdate(config_options=config_options))
            case ModeInfo():
                return
            case _ as unreachable:
                assert_never(unreachable)

    def available_commands(self, commands: Sequence[BaseCommand]) -> list[v2.AvailableCommand]:
        """``commands`` as ACP v2 commands, with the remote agent's that they don't shadow."""
        available: list[v2.AvailableCommand] = list(acp_commands(commands))
        names = {cmd.name for cmd in commands}
        return available + [
            c for c in self._remote_commands if not (isinstance(c, v2.Command) and c.name in names)
        ]

    async def commands_changed(self, commands: Sequence[BaseCommand]) -> None:
        update = v2.AvailableCommandsUpdate(available_commands=self.available_commands(commands))
        await self._session.send_update(update)

    async def error(self, message: str) -> None:
        await self._session.send_update(v2.Notice(severity="error", title=message))

    async def text(self, text: str) -> None:
        chunk = v2.AgentMessageChunk(
            message_id=self._text_message_id,
            content=v2.TextContent(text=text),
        )
        await self._session.send_update(chunk)

    async def command_started(
        self, call_id: str, title: str, kind: CommandToolKind, *, name: str
    ) -> None:
        update = v2.ToolCallSessionUpdate(
            tool_call_id=call_id,
            name=name,
            title=title,
            kind=kind,
            status="pending",
        )
        await self._session.send_update(update)

    async def command_updated(
        self,
        call_id: str,
        *,
        status: CommandToolStatus,
        title: str | None = None,
        text: str | None = None,
    ) -> None:
        content = [v2.Content(content=v2.TextContent(text=text))] if text is not None else MISSING
        update = v2.ToolCallSessionUpdate(
            tool_call_id=call_id,
            status=status,
            title=given(title),
            content=content,
        )
        await self._session.send_update(update)


class V2TurnOutput:
    """A turn's events as ACP v2 session updates."""

    def __init__(self, output: V2SessionOutput) -> None:
        self._output = output
        self._session = output._session
        self._converter: ACPEventConverter | None = None

    async def start(self) -> None:
        session = self._session
        self._converter = self._output._converter(
            context_window=await session._get_context_window(),
            session_cost=session.total_cost,
            token_totals=session.token_totals,
        )

    async def event(self, event: RichAgentStreamEvent[Any]) -> None:
        assert self._converter is not None, "start() comes first"
        await self._output.send(self._output.terminals.updates(event))
        if await self._output.subagents(event, self._converter):  # A child session's
            return
        if isinstance(event, SteerInsertedEvent):
            await self._session.on_steer_inserted(event.steer_id)
            return
        if isinstance(event, RunStartedEvent):
            await self._session.on_agent_streaming()
        elif isinstance(event, RunErrorEvent):
            # The turn's idle reports it (stopReason "error"); no notice on top. Only a
            # background run's error, which has no idle, becomes a notice.
            self._output.run_error = event
        if not isinstance(event, RunStartedEvent | StreamCompleteEvent):
            await self._session.dispatch_waiting_steers()
        if not isinstance(event, RunErrorEvent):
            async with closing(self._converter.convert(without_terminal_text(event))) as updates:
                async for update in updates:
                    await self._session.send_update(update)
        await self._output.send(self._output.cancellable.updates(event))  # After tool call's own

    async def finish(self, outcome: TurnOutcome) -> None:
        converter = self._converter
        assert converter is not None, "start() comes first"
        session = self._session
        registry = session.subagents
        is_cancelled = isinstance(outcome, TurnCancelled)
        await self._output.send_to(registry.end_turn(session.session_id, cancelled=is_cancelled))
        session.total_cost = converter.session_cost
        match outcome:
            case TurnCompleted():
                session.last_usage = converter.last_usage
            case TurnCancelled():
                pending = converter.pending_tool_calls()
                terminal_exits = self._output.terminals.end(pending)
                cancelled = [u async for u in converter.cancel_pending_tools()]
                await self._output.send([*terminal_exits, *cancelled])
            case TurnFailed() | TurnLimitReached() | TurnRefused():
                pass  # The idle reports it (a failure as stopReason "error" with the error)
            case _ as unreachable:
                assert_never(unreachable)
