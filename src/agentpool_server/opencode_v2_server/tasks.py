"""Agent tasks (subagent runs, background commands) of a session, listed as OpenCode jobs.

Tasks come from the agent's ``Task*Event``s. Like OpenCode, a subagent job names the child
session its run is shown in (``childSessionID``, see ``children.py``); the session itself
when there is none.

A background task can end after its turn: the agent then reports it as a background event
(``BaseAgent.background_event``), which the server routes to the session's tracker.

Like OpenCode's own jobs, a task is listed until its result has been consumed: until the
end of the execution it finished in, or of the turn the agent takes to react to it
(Claude Code does so on its own). Clients such as ``opencode run`` wait for every listed
job, so finished tasks must not linger. Each change of a task is reported (``on_change``), so
the server can publish ``experimental.job.updated``, which clients follow instead of polling.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from agentpool.agents.events import (
    SubAgentEvent,
    TaskFinishedEvent,
    TaskStartedEvent,
    TaskUpdatedEvent,
)
from agentpool.utils.time_utils import now_ms
from opencode_v2_sdk.models import JobShell, JobSubagent, JobTime


if TYPE_CHECKING:
    from collections.abc import Callable

    from agentpool.agents.events import RichAgentStreamEvent, StreamWithCommandsEvent


type JobStatus = Literal["running", "completed", "error", "cancelled"]


@dataclass
class _Task:
    start: TaskStartedEvent
    description: str
    started: int
    status: JobStatus = "running"
    completed: int | None = None


@dataclass
class TaskTracker:
    """Tasks of one session."""

    session_id: str
    tasks: dict[str, _Task] = field(default_factory=dict)
    on_change: Callable[[JobShell | JobSubagent], None] | None = None
    """Called with the task's job whenever a task starts, changes or finishes."""
    child_session: Callable[[str | None], str | None] | None = None
    """The child session of a subagent run, by the tool call that started it."""

    def observe(self, event: StreamWithCommandsEvent[Any] | RichAgentStreamEvent[Any]) -> None:
        """Record task events (also those of subagents)."""
        match event:
            case TaskStartedEvent(task_id=task_id, description=description):
                self.tasks[task_id] = _Task(start=event, description=description, started=now_ms())
                self._changed(task_id)
            case TaskUpdatedEvent(task_id=task_id, description=str() as description) if (
                task := self.tasks.get(task_id)
            ) is not None:
                task.description = description
                self._changed(task_id)
            case TaskFinishedEvent(task_id=task_id, status=status) if (
                task := self.tasks.get(task_id)
            ) is not None:
                task.status = "error" if status == "failed" else status
                task.completed = now_ms()
                self._changed(task_id)
            case SubAgentEvent(event=inner):
                self.observe(inner)
            case _:
                pass

    def _changed(self, task_id: str) -> None:
        if self.on_change is not None:
            self.on_change(self._job(task_id, self.tasks[task_id]))

    def consume_finished(self) -> None:
        """Drop finished tasks: an execution of the session has seen their results."""
        self.tasks = {k: task for k, task in self.tasks.items() if task.status == "running"}

    def _child_session(self, tool_call_id: str | None) -> str:
        child = self.child_session(tool_call_id) if self.child_session is not None else None
        return child or self.session_id

    def jobs(self) -> list[JobShell | JobSubagent]:
        """The tasks as OpenCode jobs."""
        return [self._job(task_id, task) for task_id, task in self.tasks.items()]

    def _job(self, task_id: str, task: _Task) -> JobShell | JobSubagent:
        time = JobTime(started=task.started, completed=task.completed)
        if task.start.kind == "shell":
            return JobShell(
                id=task_id,
                session_id=self.session_id,
                status=task.status,
                title=task.description,
                time=time,
                shell_id=task_id,
                command=task.description,
            )
        return JobSubagent(
            id=task_id,
            session_id=self.session_id,
            status=task.status,
            title=task.description,
            time=time,
            child_session_id=self._child_session(task.start.tool_call_id),
            agent=task.start.agent_type or task.start.kind,
            description=task.description,
        )
