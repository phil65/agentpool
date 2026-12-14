"""Codex's own subagents: threads of their own, shown within the turn that started them.

Codex reports a subagent twice: as an item of the thread that started it (``subAgentActivity``,
or a ``spawnAgent`` call in older models) and as turns of the subagent's thread. The item
names the subagent and its tool call, the thread's events are its activity. The thread's
events can arrive before the item was read: they wait for it.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, assert_never

from codexed.models import (
    ErrorMessage,
    ItemAgentMessageDeltaNotification,
    ItemCommandExecutionOutputDeltaNotification,
    ItemCompletedEvent,
    ItemMcpToolCallProgressNotification,
    ItemPlanDeltaNotification,
    ItemReasoningSummaryTextDeltaNotification,
    ItemReasoningTextDeltaNotification,
    ItemStartedEvent,
    ThreadItemCollabAgentToolCall,
    ThreadItemSubAgentActivity,
    ThreadTokenUsageUpdatedEvent,
    TurnCompletedEvent,
    TurnPlanUpdatedMessage,
    TurnStartedEvent,
)

from agentpool.agents.events import (
    StepCompletedEvent,
    SubAgentEvent,
    TaskFinishedEvent,
    TaskStartedEvent,
    TaskUsage,
    ToolCallStartEvent,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from codexed.models import CodexEvent, TurnStatus

    from agentpool.agents.codex_agent.stream_adapter import CodexStreamedResponse
    from agentpool.agents.events import RichAgentStreamEvent
    from agentpool.agents.events.events import TaskOutcome

type SubagentItem = ThreadItemSubAgentActivity | ThreadItemCollabAgentToolCall
"""Items that can name subagents."""

DESCRIPTION_CHARS = 100


def thread_of(event: CodexEvent) -> str | None:
    """The thread an event of a turn belongs to (None for events that are no part of one)."""
    match event:
        case (
            TurnStartedEvent(params=data)
            | TurnCompletedEvent(params=data)
            | ItemStartedEvent(params=data)
            | ItemCompletedEvent(params=data)
            | ItemAgentMessageDeltaNotification(params=data)
            | ItemPlanDeltaNotification(params=data)
            | ItemReasoningTextDeltaNotification(params=data)
            | ItemReasoningSummaryTextDeltaNotification(params=data)
            | ItemCommandExecutionOutputDeltaNotification(params=data)
            | ItemMcpToolCallProgressNotification(params=data)
            | ThreadTokenUsageUpdatedEvent(params=data)
            | TurnPlanUpdatedMessage(params=data)
            | ErrorMessage(params=data)
        ):
            return data.thread_id
        case _:
            return None


def task_outcome(status: TurnStatus) -> TaskOutcome:
    """How a subagent's turn ended, as the outcome of its task."""
    match status:
        case "completed" | "inProgress":
            return "completed"
        case "interrupted":
            return "cancelled"
        case "failed":
            return "failed"
        case _ as unreachable:
            assert_never(unreachable)


@dataclass(kw_only=True)
class CodexSubagent:
    """A subagent of Codex: a thread started by another thread."""

    thread_id: str
    parent_thread_id: str
    name: str
    description: str
    tool_call_id: str
    """The call that started it."""
    depth: int
    adapter: CodexStreamedResponse | None = None
    """Converts the events of its running turn (None between its turns)."""
    turn_id: str | None = None
    text: str = ""
    """What its running (or last) turn wrote."""
    usage: TaskUsage = field(default_factory=TaskUsage)


@dataclass(kw_only=True)
class CodexSubagents:
    """The subagents of a Codex agent's threads, by thread ID."""

    new_adapter: Callable[[str], CodexStreamedResponse]
    """Creates the adapter for a turn of a thread."""
    _agents: dict[str, CodexSubagent] = field(default_factory=dict)
    _early: dict[str, list[CodexEvent]] = field(default_factory=dict)
    """Events of threads no item has named yet."""

    def get(self, thread_id: str) -> CodexSubagent | None:
        return self._agents.get(thread_id)

    @property
    def running(self) -> bool:
        """Whether one of them works at something."""
        return any(agent.adapter is not None for agent in self._agents.values())

    def root(self, thread_id: str) -> str:
        """The thread whose turn ``thread_id`` works for (itself, if it's no subagent's)."""
        while (agent := self._agents.get(thread_id)) is not None:
            thread_id = agent.parent_thread_id
        return thread_id

    def add(self, item: SubagentItem, parent_thread_id: str) -> list[str]:
        """Remember the subagents ``item`` (of ``parent_thread_id``) names: the new ones."""
        match item:
            case ThreadItemSubAgentActivity(agent_thread_id=thread_id, agent_path=path):
                names = {thread_id: path.rsplit("/", 1)[-1] or "subagent"}
                prompt = None
            case ThreadItemCollabAgentToolCall(tool="spawnAgent", prompt=prompt):
                names = dict.fromkeys(item.receiver_thread_ids, "subagent")
            case ThreadItemCollabAgentToolCall():
                return []
            case _ as unreachable:
                assert_never(unreachable)
        parent = self._agents.get(parent_thread_id)
        # A subagent can message the thread it works for, which is no subagent itself
        root = self.root(parent_thread_id)
        new = {k: v for k, v in names.items() if k not in self._agents and k != root}
        for thread_id, name in new.items():
            description = " ".join(prompt.split())[:DESCRIPTION_CHARS] if prompt else name
            self._agents[thread_id] = CodexSubagent(
                thread_id=thread_id,
                parent_thread_id=parent_thread_id,
                name=name,
                description=description,
                tool_call_id=item.id,
                depth=parent.depth + 1 if parent is not None else 1,
            )
        return list(new)

    def hold(self, thread_id: str, event: CodexEvent) -> None:
        """Keep an event of a thread not named yet."""
        self._early.setdefault(thread_id, []).append(event)

    def drop_early(self) -> None:
        """Forget the events of threads nobody named."""
        self._early = {k: v for k, v in self._early.items() if k in self._agents}

    def clear(self) -> None:
        self._agents.clear()
        self._early.clear()

    async def convert(
        self, thread_id: str, event: CodexEvent | None = None
    ) -> AsyncIterator[RichAgentStreamEvent[Any]]:
        """Events for the turn that started the subagent: what waited, then ``event``."""
        agent = self._agents[thread_id]
        waiting = self._early.pop(thread_id, [])
        for native in waiting if event is None else [*waiting, event]:
            async for converted in self._convert(agent, native):
                yield converted

    async def _convert(
        self, agent: CodexSubagent, event: CodexEvent
    ) -> AsyncIterator[RichAgentStreamEvent[Any]]:
        if isinstance(event, TurnStartedEvent):
            agent.adapter = self.new_adapter(agent.thread_id)
            agent.turn_id = event.params.turn.id
            agent.text = ""
            agent.usage = TaskUsage()
            parent = agent.parent_thread_id
            yield TaskStartedEvent(
                task_id=agent.thread_id,
                kind="agent",
                description=agent.description,
                tool_call_id=agent.tool_call_id,
                background=True,  # The spawning call returns at once
                agent_type=agent.name,
                parent_task_id=parent if parent in self._agents else None,
                depth=agent.depth,
                stoppable=True,
            )
        if (adapter := agent.adapter) is None:
            return  # After its turn, or of a turn whose start we missed
        async for inner in adapter.convert(event):
            match inner:
                case StepCompletedEvent(usage=usage):
                    agent.usage.total_tokens += usage.input_tokens + usage.output_tokens
                case ToolCallStartEvent():
                    agent.usage.tool_uses += 1
                case TaskStartedEvent() | TaskFinishedEvent() | SubAgentEvent():
                    yield inner  # Says itself whose it is
                    continue
                case _:
                    pass
            yield self._wrap(agent, inner)
        match event:
            case TurnCompletedEvent(params=data):
                status, duration = data.turn.status, data.turn.duration_ms
            case ErrorMessage(params=data) if not data.will_retry:  # The turn is over
                status, duration = "failed", None
            case _:
                return
        for inner in adapter.close_part():
            yield self._wrap(agent, inner)
        agent.text = adapter.final_response or ""
        agent.adapter = None
        agent.usage.duration_ms = duration or 0
        error = adapter.turn_error
        yield TaskFinishedEvent(
            task_id=agent.thread_id,
            status=task_outcome(status),
            summary=(error.message if error is not None else agent.text) or None,
            usage=agent.usage,
        )

    @staticmethod
    def _wrap(agent: CodexSubagent, event: RichAgentStreamEvent[Any]) -> SubAgentEvent:
        return SubAgentEvent(
            source_name=agent.name,
            source_type="agent",
            event=event,
            depth=agent.depth,
            parent_tool_call_id=agent.tool_call_id,
        )
