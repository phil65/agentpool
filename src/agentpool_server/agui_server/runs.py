"""Runs of AG-UI threads: a request in, its events out.

A run is a turn of the agent, or a part of one: a turn that calls the application's tools
or asks its user something waits, and the run ends (``served_turns.live_turns``). The
client's next run brings the results and answers, and streams the rest of the turn.
"""

import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
import json
from typing import TYPE_CHECKING, Any

from ag_ui.core import RunErrorEvent, ToolMessage

from agentpool.agents.native_agent import Agent
from agentpool.log import get_logger
from agentpool_server.agui_server.events import RunEvents, TurnItems
from agentpool_server.agui_server.inputs import (
    client_result,
    context_messages,
    history,
    instructions,
    user_content,
)
from agentpool_server.agui_server.interrupts import InterruptInputProvider, ResumeError
from agentpool_server.agui_server.threads import (
    Continuation,
    ThreadLog,
    ThreadLogs,
    agrees,
    conversation,
)
from agentpool_server.served_turns.client_tools import ClientTools, ClientToolSchemaError
from agentpool_server.served_turns.conversations import (
    ConversationConflictError,
    Conversations,
    ResponseNotFoundError,
    ResponseRef,
)
from agentpool_server.served_turns.live_turns import (
    DEFAULT_TIMEOUT,
    CallsWaiting,
    LiveTurn,
    LiveTurns,
    TurnEnded,
)


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from ag_ui.core import Event, RunAgentInput, Tool

    from agentpool import AgentPool
    from agentpool.agents.base_agent import BaseAgent
    from agentpool_server.served_turns.client_tools import ClientResult
    from agentpool_server.served_turns.conversations import Turn


logger = get_logger(__name__)

SETTLE_TIME = 0.05
"""Seconds without an event after which a turn that only waits for the client ends its run
(calls of one model step start waiting one after the other)."""

QUIET_TIME = 1.0
"""The same for a turn that also does something else (a slow tool, a subagent): its events
then come with the next run."""


class RunRefusedError(ValueError):
    """The request can't run: what it answers isn't there, or it doesn't answer enough."""


@dataclass
class _ThreadTurn:
    """A turn of a thread, over the runs it takes."""

    key: str
    agent: BaseAgent[Any, Any]
    live: LiveTurn
    questions: InterruptInputProvider
    client_tools: ClientTools | None
    log: ThreadLog
    """The thread before the turn."""
    items: TurnItems = field(default_factory=TurnItems)
    paused_at: ThreadLog = field(default_factory=ThreadLog)
    """The thread when the turn's last run ended, waiting."""

    @property
    def is_waiting(self) -> bool:
        """Whether the turn waits for the client."""
        calls = self.client_tools.pending if self.client_tools is not None else {}
        return bool(calls or self.questions.pending)


class ThreadRuns:
    """Serves the runs of all threads."""

    def __init__(self, pool: AgentPool[Any], timeout: float = DEFAULT_TIMEOUT) -> None:
        """Serve the pool's agents.

        Args:
            pool: The pool whose agents run
            timeout: Seconds a turn waits for the client's next run before it is cancelled
        """
        self.pool = pool
        self.timeout = timeout
        self._conversations: dict[str, Conversations] = {}
        self._logs = ThreadLogs()
        self._live = LiveTurns(timeout)
        self._waiting: dict[str, _ThreadTurn] = {}
        """Turns waiting for their client, by thread."""

    async def close(self) -> None:
        """Cancel the turns waiting for their clients (the server stops)."""
        await self._live.close()

    async def run(
        self, agent: BaseAgent[Any, Any], run_input: RunAgentInput
    ) -> AsyncGenerator[Event]:
        """The events of the run ``run_input`` asks for.

        Closing the generator before its end (the client went away) stops the turn.
        """
        try:
            turn = await self._open(agent, run_input)
        except RunRefusedError as e:
            logger.info("Refused an AG-UI run", agent=agent.name, reason=str(e))
            yield RunErrorEvent(message=str(e), code="invalid_request")
            return
        except Exception as e:
            logger.exception("Could not start an AG-UI run", agent=agent.name)
            yield RunErrorEvent(message=str(e) or type(e).__name__)
            return
        events = RunEvents(run_input, turn.items)
        finished = False
        try:
            for event in events.start():
                yield event
            while not finished:
                item = await turn.live.next_item(self._patience(turn, events))
                match item:
                    case None if not turn.is_waiting:  # Answered meanwhile: it goes on
                        out = []
                    case None:  # It has been quiet long enough: the turn waits for the client
                        out, finished = self._pause(turn, events), True
                    case CallsWaiting():
                        out = []
                    case TurnEnded(error=error):
                        out, finished = _last_events(events, error), True
                        self._record(turn, events)
                    case _:
                        out = events.handle(item)
                for event in out:
                    yield event
        except Exception as e:  # A bug of ours: the client still learns that the run is over
            logger.exception("An AG-UI run broke", agent=agent.name)
            for event in events.fail(f"Internal error: {e}"):
                yield event
        finally:
            if not finished:
                turn.live.cancel()

    # --- starting a run -------------------------------------------------------------------

    async def _open(self, agent: BaseAgent[Any, Any], run_input: RunAgentInput) -> _ThreadTurn:
        """The turn the run streams: the one waiting for it, or a new one.

        Raises:
            RunRefusedError: The request doesn't fit what the thread waits for
        """
        key = f"{agent.name}\x1f{run_input.thread_id}"
        found = self._logs.find(agent.name, run_input.thread_id, run_input.messages)
        if (waiting := self._waiting.get(key)) is not None and not waiting.live.done:
            if agrees(waiting.paused_at, run_input.messages):
                self._resume(waiting, run_input)
                return waiting
            _check_answerable(run_input, found)  # Before it costs the waiting turn
            # The client went back, or on with something else: nobody will answer
            logger.info("Stopped a waiting AG-UI turn: its thread changed", thread=key)
            self._waiting.pop(key, None)
            await self._live.cancel(waiting.live)
        _check_answerable(run_input, found)
        if run_input.resume:
            logger.warning("Answers to unknown interrupts: ignored", thread=key)
        return await self._start(key, agent, run_input, found)

    def _resume(self, turn: _ThreadTurn, run_input: RunAgentInput) -> None:
        """Hand the client's results and answers to the turn waiting for them.

        Raises:
            RunRefusedError: A question stays open. It keeps waiting: an approval nobody
                gave is none, and neither is it a denial.
        """
        entries = run_input.resume or []
        try:
            turn.questions.check(entries)
        except ResumeError as e:
            raise RunRefusedError(str(e)) from e
        session_id = turn.live.turn.session_id
        news = self._news(turn, run_input)
        if news:  # The user said something too: they get their answer after this one
            turn.agent.queue_prompt(*news, session_id=session_id)
        if (tools := turn.client_tools) is not None and tools.pending:
            given = {m.tool_call_id: m for m in run_input.messages if isinstance(m, ToolMessage)}
            results: dict[str, ClientResult] = {}
            for call_id in tools.pending:
                if (message := given.get(turn.items.wire_id(call_id))) is not None:
                    results[call_id] = client_result(message)
                else:
                    logger.warning("The client left a call of its tools unanswered", call=call_id)
                    results[call_id] = "The application gave no result for this call."
            tools.resolve(results)
        turn.questions.resolve(entries)
        self._live.resumed(turn.live)
        self._waiting.pop(turn.key, None)

    def _news(self, turn: _ThreadTurn, run_input: RunAgentInput) -> list[Any]:
        """What the user said since the turn's last run ended."""
        logs = ThreadLogs()
        logs.record("", "", turn.paused_at)
        found = logs.find("", "", run_input.messages)
        return list(user_content(found.prompt, media=turn.agent.capabilities.multimodal_input))

    async def _start(
        self, key: str, agent: BaseAgent[Any, Any], run_input: RunAgentInput, found: Continuation
    ) -> _ThreadTurn:
        """Start a new turn with what the user said."""
        prompt = user_content(found.prompt, media=agent.capabilities.multimodal_input)
        talk = conversation(run_input.messages)
        ends_with_results = bool(talk) and isinstance(talk[-1], ToolMessage)
        if not prompt and not (isinstance(agent, Agent) and (ends_with_results or not talk)):
            # Native agents can go on from results, or with instructions alone
            raise RunRefusedError("The messages have nothing for the agent to answer")
        client_tools = _client_tools(agent, run_input.tools or [])
        questions = InterruptInputProvider(self.timeout)
        stack = AsyncExitStack()
        turn, log = await self._open_turn(stack, agent, run_input, found, client_tools)
        turn.input_provider = questions
        live = LiveTurn(turn, stack, prompt, client_tools)
        questions.bind(live.calls_waiting)
        names: frozenset[str] = frozenset()
        if client_tools is not None:
            client_tools.bind(live.calls_waiting)
            names = client_tools.names
        items = TurnItems(client_tools=names)
        thread_turn = _ThreadTurn(key, agent, live, questions, client_tools, log, items)
        live.on_end(lambda: self._ended(thread_turn))
        live.start()
        return thread_turn

    def _ended(self, turn: _ThreadTurn) -> None:
        turn.questions.close()
        if self._waiting.get(turn.key) is turn:  # Nobody came back for it in time
            del self._waiting[turn.key]

    async def _open_turn(
        self,
        stack: AsyncExitStack,
        agent: BaseAgent[Any, Any],
        run_input: RunAgentInput,
        found: Continuation,
        client_tools: ClientTools | None,
    ) -> tuple[Turn, ThreadLog]:
        """Enter the turn on ``stack``: in the thread's session if it goes on from there."""
        if (conversations := self._conversations.get(agent.name)) is None:
            conversations = Conversations(self.pool, agent, configured_model=None)
            self._conversations[agent.name] = conversations
        providers = [client_tools.provider] if client_tools is not None else []
        missing = context_messages(found.before)
        # Instructions of ours are gone after their turn, unless they went with the prompt
        forgets = agent.capabilities.session_instructions
        told = instructions(run_input, None if forgets else found.log.state)
        # An agent with our history gets the messages the session lacks as a new session;
        # one with its own keeps it, and is told what it missed
        if found.reference is not None and not (found.before and conversations.keeps_history):
            try:
                turn = await stack.enter_async_context(
                    conversations.turn(
                        found.reference,
                        model=None,
                        instructions=told,
                        context=missing,
                        providers=providers,
                    )
                )
            except (ConversationConflictError, ResponseNotFoundError) as e:
                logger.info("An AG-UI thread starts a new session", reason=str(e))
            else:
                return turn, found.log
        talk = conversation(run_input.messages)
        before = talk[: len(talk) - len(found.prompt)]
        turn = await stack.enter_async_context(
            conversations.turn(
                None,
                model=None,
                instructions=told,
                context=context_messages(before),
                history=history(before),
                providers=providers,
            )
        )
        return turn, ThreadLog()

    # --- ending a run ---------------------------------------------------------------------

    def _patience(self, turn: _ThreadTurn, events: RunEvents) -> float | None:
        """Seconds without an event after which the run ends (None: not while it works)."""
        if not turn.is_waiting:
            return None
        waits = {question.tool_call_id for question in turn.questions.pending.values()}
        step: set[str] = set()
        if (tools := turn.client_tools) is not None and tools.pending:
            waits |= tools.pending.keys()
            # Calls that are still to start
            step = tools.step_calls - {call.call_id for call in turn.items.calls}
        return SETTLE_TIME if events.running_calls() <= waits and not step else QUIET_TIME

    def _pause(self, turn: _ThreadTurn, events: RunEvents) -> list[Event]:
        """End the run; the turn waits for the client's next one."""
        out: list[Event] = []
        pending = list(turn.client_tools.pending.values()) if turn.client_tools else []
        for call in pending:
            out += events.show_call(call.call_id, call.name, call.arguments)
        for question in turn.questions.pending.values():
            if question.tool_name and (call_id := question.tool_call_id) is not None:
                out += events.show_call(
                    call_id, question.tool_name, json.dumps(question.tool_input)
                )
        out += events.pause(turn.questions.interrupts())
        turn.paused_at = ThreadLog().extended(conversation(events.thread.messages), "")
        other = self._waiting.get(turn.key)
        if other is not None and other is not turn:
            # Two runs of the thread at once: a thread goes on from one place, the latest
            logger.info("Stopped a waiting AG-UI turn: another one took over", thread=turn.key)
            self._live.resumed(other.live)
            other.live.cancel()
        self._waiting[turn.key] = turn
        self._live.waiting(turn.key, turn.live, [call.call_id for call in pending])
        return out

    def _record(self, turn: _ThreadTurn, events: RunEvents) -> None:
        """Remember where the thread stands, now that the turn has ended."""
        if events.final is None:  # It failed or was cut off: the session doesn't have it
            return
        session_id = turn.live.turn.session_id
        answer = ResponseRef(session_id, events.final.message.message_id).encode()
        log = turn.log.extended(conversation(events.thread.messages), answer, events.thread.state)
        self._logs.record(turn.agent.name, events.thread_id, log)


def _check_answerable(run_input: RunAgentInput, found: Continuation) -> None:
    """Check that a request with answers for no waiting turn says something else too.

    Raises:
        RunRefusedError: It only has the answers
    """
    if run_input.resume and not found.prompt:
        msg = "Nothing waits for these answers (resume): the run has ended or timed out"
        raise RunRefusedError(msg)


def _last_events(events: RunEvents, error: BaseException | None) -> list[Event]:
    match error:
        case None:
            return events.finish()
        case asyncio.CancelledError():
            return events.cancel()
        case _:
            return events.fail(str(error) or type(error).__name__)


def _client_tools(agent: BaseAgent[Any, Any], tools: Sequence[Tool]) -> ClientTools | None:
    """The application's tools, for agents that can call them."""
    if not tools:
        return None
    if not agent.capabilities.session_tools:
        logger.warning("Agent cannot call the application's tools", agent=agent.name)
        return None
    usable: list[Tool] = []
    for tool in tools:
        try:
            ClientTools([tool])
        except ClientToolSchemaError as e:
            logger.warning("Skipped a tool of the application", reason=str(e))
        else:
            usable.append(tool)
    return ClientTools(usable) if usable else None
