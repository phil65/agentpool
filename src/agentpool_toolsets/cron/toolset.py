"""Cron scheduling toolset: agents schedule prompts for themselves at runtime."""

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import ValidationError
from upathtools import to_upath

from agentpool.log import get_logger
from agentpool.messaging.chat_routes import ChatRouteError, current_chat, deliver_to_chat
from agentpool.resource_providers import ResourceProvider
from agentpool.talk.sessions import SessionPicker, run_in
from agentpool.utils.identifiers import safe_segment
from agentpool_toolsets.cron.models import CronSchedule
from agentpool_toolsets.cron.service import CronService, default_store_path


if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import TracebackType

    from upath import UPath

    from agentpool.agents.base_agent import BaseAgent
    from agentpool.tools.base import Tool
    from agentpool_toolsets.cron.models import CronJob


logger = get_logger(__name__)

AGENT_PLACEHOLDER = "{agent}"
"""Replaced by the agent's name in a configured store path."""


def job_session_id(agent_name: str, job_id: str) -> str:
    """The standing session a job's runs take place in."""
    return f"cron/{safe_segment(agent_name)}/{safe_segment(job_id)}"


def parse_schedule(
    *,
    every_seconds: int | None = None,
    cron_expr: str | None = None,
    tz: str | None = None,
    at: str | None = None,
) -> CronSchedule:
    """The schedule of ``cron_add``'s arguments (exactly one of the three kinds).

    An ``at`` time without an offset is read in ``tz`` (UTC without one).

    Raises:
        ValueError: Not exactly one kind given, or an invalid value
    """
    if sum(x is not None for x in (every_seconds, cron_expr, at)) != 1:
        msg = "give exactly one of every_seconds, cron_expr or at"
        raise ValueError(msg)
    try:
        zone = ZoneInfo(tz) if tz else UTC
    except (ZoneInfoNotFoundError, ValueError) as e:
        msg = f"unknown time zone {tz!r}"
        raise ValueError(msg) from e
    try:
        if every_seconds is not None:
            if every_seconds < 1:
                msg = "every_seconds must be at least 1"
                raise ValueError(msg)
            return CronSchedule(kind="every", every=timedelta(seconds=every_seconds))
        if cron_expr is not None:
            return CronSchedule(kind="cron", expr=cron_expr, tz=tz)
        assert at is not None
        try:
            when = datetime.fromisoformat(at)
        except ValueError as e:
            msg = f"invalid ISO 8601 time {at!r}"
            raise ValueError(msg) from e
        if when.tzinfo is None:
            when = when.replace(tzinfo=zone)
        return CronSchedule(kind="at", at=when.astimezone(UTC))
    except ValidationError as e:
        msg = f"invalid schedule: {e}"
        raise ValueError(msg) from e


class CronTools(ResourceProvider):
    """Tools to add, list and remove scheduled jobs of the agent the toolset belongs to.

    The agent is the one the toolset is configured on (``attach_agent``, for every agent
    type); its jobs start running as the agent starts and stop with it. Each job runs in
    a standing session of its own (``cron/<agent>/<job id>``), so its runs share a
    history. A job created in a chat of the chat server sends its results to that chat. If
    the chat server doesn't run in this process, they wait in the store file for the
    process where it does (the last one of each job).

    Args:
        store_path: The store file (``{agent}`` is replaced by the agent's name);
            None: a file per agent in the user data directory
        name: Provider name
    """

    kind = "tools"

    def __init__(self, store_path: str | None = None, name: str = "cron") -> None:
        super().__init__(name=name)
        self._store_path = store_path
        self._agent: BaseAgent[Any, Any] | None = None
        self._service: CronService | None = None
        self._sessions = SessionPicker()

    @property
    def service(self) -> CronService | None:
        """The running job service (None before the agent started)."""
        return self._service

    def attach_agent(self, agent: BaseAgent[Any, Any]) -> None:
        """Run the jobs on ``agent``."""
        self._agent = agent

    def store_path_for(self, agent_name: str) -> UPath:
        """The store file of ``agent_name``'s jobs."""
        if self._store_path is None:
            return default_store_path(agent_name)
        path = self._store_path.replace(AGENT_PLACEHOLDER, safe_segment(agent_name))
        return to_upath(path).expanduser()

    async def __aenter__(self) -> Self:
        """Start running the agent's jobs."""
        if self._agent is None:
            msg = f"Cron toolset {self.name!r}: no agent attached (it runs the jobs)"
            raise RuntimeError(msg)
        if self._service is None:
            path = self.store_path_for(self._agent.name)
            self._service = CronService(
                path, self._agent.name, on_job=self._run_job, deliver=self._deliver
            )
        await self._service.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Stop running jobs."""
        if self._service is not None:
            await self._service.stop()

    async def _run_job(self, job: CronJob) -> None:
        """Run the job's prompt in its session, then send the result to its chat."""
        agent = self._agent
        if agent is None:
            msg = f"Cron job {job.name!r}: no agent attached to the cron toolset"
            raise RuntimeError(msg)
        session_id = job.state.session_id or job_session_id(agent.name, job.id)
        session = await self._sessions.open(agent, session_id, parent_id=None)
        job.state.session_id = session_id
        prompt = f"<scheduled-job name={job.name!r} id={job.id!r}>\n{job.prompt}\n</scheduled-job>"
        message = await run_in(agent, prompt, session)
        if job.deliver_to is not None:
            job.state.undelivered = str(message.content)
            await self._deliver(job)

    async def _deliver(self, job: CronJob) -> bool | None:
        """Send a job's undelivered result to its chat (see :class:`CronService`)."""
        if job.deliver_to is None or job.state.undelivered is None:
            return None
        try:
            await deliver_to_chat(job.deliver_to, job.state.undelivered)
        except ChatRouteError as e:
            if job.state.last_delivery_error != str(e):
                logger.warning("Cron result not delivered", job_id=job.id, reason=str(e))
            job.state.last_delivery_error = str(e)
            return None
        except Exception as e:
            job.state.last_delivery_error = f"{type(e).__name__}: {e}"
            logger.exception("Cron result not delivered", job_id=job.id)
            return False
        job.state.undelivered = job.state.last_delivery_error = None
        return True

    async def get_tools(self) -> Sequence[Tool]:
        """Return cron management tools."""
        return [
            self.create_tool(self.cron_add, category="other"),
            self.create_tool(self.cron_list, category="read", read_only=True, idempotent=True),
            self.create_tool(self.cron_remove, category="delete"),
        ]

    def _running_service(self) -> CronService:
        if self._service is None or not self._service.running:
            msg = "the cron service is not running (the agent has not started)"
            raise RuntimeError(msg)
        return self._service

    async def cron_add(
        self,
        message: str,
        name: str | None = None,
        every_seconds: int | None = None,
        cron_expr: str | None = None,
        tz: str | None = None,
        at: str | None = None,
    ) -> str:
        """Schedule a prompt for yourself: once, at an interval, or by a cron expression.

        Exactly one of ``every_seconds``, ``cron_expr`` or ``at`` says when it runs. The
        job runs in a conversation of its own; scheduled from a chat, its result is sent
        to that chat.

        Args:
            message: What you will be asked when the job runs (e.g. the reminder text)
            name: A short label (default: the start of the message)
            every_seconds: Run every N seconds
            cron_expr: Cron expression like ``0 9 * * 1-5``, read in ``tz``
            tz: IANA time zone (e.g. ``Europe/Berlin``) for ``cron_expr``, and for an
                ``at`` without an offset. Default: UTC
            at: ISO 8601 time to run once (e.g. ``2026-03-01T10:30:00+01:00``)

        Returns:
            The job's id and its next run (UTC)
        """
        try:
            service = self._running_service()
            schedule = parse_schedule(
                every_seconds=every_seconds, cron_expr=cron_expr, tz=tz, at=at
            )
        except (RuntimeError, ValueError) as e:
            return f"Error: {e}"
        if (first := schedule.next_run(datetime.now(UTC))) is None:
            return f"Error: the schedule ({schedule.describe()}) never runs"
        job = service.add_job(
            name=name or message[:30],
            schedule=schedule,
            prompt=message,
            deliver_to=current_chat(),
            delete_after_run=schedule.kind == "at",
        )
        target = f", results go to {job.deliver_to}" if job.deliver_to else ""
        return f"Created job {job.name!r} (id: {job.id}), next run {first.isoformat()}{target}"

    async def cron_list(self) -> str:
        """List your scheduled jobs.

        Returns:
            One line per job: id, schedule, next run and how the last run went
        """
        try:
            service = self._running_service()
        except RuntimeError as e:
            return f"Error: {e}"
        jobs = service.list_jobs()
        if not jobs:
            return "No scheduled jobs."
        lines = []
        for job in jobs:
            state = job.state
            next_run = state.next_run_at.isoformat() if state.next_run_at else "-"
            last = state.last_status or "never ran"
            if state.last_error:
                last += f" ({state.last_error})"
            line = f"- {job.name} (id: {job.id}, {job.schedule.describe()}, next: {next_run}"
            line += f", last: {last}"
            if job.deliver_to:
                line += f", to: {job.deliver_to}"
            lines.append(f"{line}): {job.prompt[:60]}")
        return "Scheduled jobs:\n" + "\n".join(lines)

    async def cron_remove(self, job_id: str) -> str:
        """Remove a scheduled job.

        Args:
            job_id: The id of the job to remove

        Returns:
            Confirmation, or an error if there is no such job
        """
        try:
            service = self._running_service()
        except RuntimeError as e:
            return f"Error: {e}"
        if service.remove_job(job_id):
            return f"Removed job {job_id}"
        return f"Job {job_id} not found"
