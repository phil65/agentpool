"""Runs one agent's scheduled jobs and keeps them in a store file."""

import asyncio
from contextlib import suppress
from datetime import UTC, datetime
from typing import TYPE_CHECKING
import uuid

import platformdirs
from pydantic import ValidationError
from upathtools import to_upath

from agentpool.log import get_logger
from agentpool.utils.atomic_files import atomic_write_text
from agentpool.utils.identifiers import safe_segment
from agentpool_toolsets.cron.models import CronJob, CronJobState, CronStore


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from upath import UPath

    from agentpool.messaging.chat_routes import ChatAddress
    from agentpool_toolsets.cron.models import CronSchedule


logger = get_logger(__name__)


class StoreUnreadableError(RuntimeError):
    """The store file exists but can't be read or parsed."""


def default_store_path(agent_name: str) -> UPath:
    """Where an agent's jobs are kept by default: a file of its own."""
    return (
        to_upath(platformdirs.user_data_dir("agentpool"))
        / "cron"
        / f"{safe_segment(agent_name)}.json"
    )


def _now() -> datetime:
    return datetime.now(UTC)


class CronService:
    """Runs the scheduled jobs of one agent.

    Jobs are kept in a JSON store file. A file can hold the jobs of several agents
    (a shared ``store_path``): each service loads and runs only its agent's jobs and
    keeps the others' as they are when it saves. Version 1 jobs (no agent) are claimed
    by the first agent that loads the file.

    One task waits for the next due job (or a change of the jobs) and runs due jobs one
    after another through ``on_job``.
    """

    def __init__(
        self,
        store_path: UPath,
        agent_name: str,
        on_job: Callable[[CronJob], Awaitable[None]],
    ) -> None:
        self.store_path = store_path
        self.agent_name = agent_name
        self.on_job = on_job
        self._jobs: list[CronJob] = []
        self._changed = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    # --- Store ------------------------------------------------------------------------

    def _read_store(self) -> CronStore:
        """The store file's jobs (empty without a file).

        Raises:
            StoreUnreadableError: The file exists but can't be read or parsed
        """
        if not self.store_path.exists():
            return CronStore()
        try:
            return CronStore.model_validate_json(self.store_path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError) as e:
            msg = f"Unreadable cron store {self.store_path}: {e}"
            raise StoreUnreadableError(msg) from e

    def _load(self) -> None:
        """Load this agent's jobs (claiming unowned version 1 jobs).

        An unreadable store is moved aside (``<name>.unreadable-<time>``, kept for
        inspection) and the agent starts without jobs: saving never overwrites it.
        """
        try:
            stored = self._read_store().jobs
        except StoreUnreadableError:
            aside = self.store_path.with_name(
                f"{self.store_path.name}.unreadable-{_now().strftime('%Y%m%dT%H%M%S')}"
            )
            logger.exception("Cron store unreadable, moved aside", path=str(aside))
            self.store_path.replace(aside)
            stored = []
        jobs = []
        for job in stored:
            if job.agent is None:
                job.agent = self.agent_name
            if job.agent == self.agent_name:
                jobs.append(job)
        self._jobs = jobs

    def _save(self) -> None:
        """Write this agent's jobs, keeping the other agents' jobs in the file.

        Written atomically (temporary file + replace). If the file can't be read now (it
        is never written half, so another program changed it), nothing is written: the
        jobs stay in memory and the next save tries again, instead of dropping the other
        agents' jobs.
        """
        own_ids = {job.id for job in self._jobs}
        try:
            stored = self._read_store().jobs
        except StoreUnreadableError:
            logger.exception("Cron jobs not saved", agent=self.agent_name)
            return
        others = [j for j in stored if j.agent != self.agent_name and j.id not in own_ids]
        store = CronStore(jobs=[*others, *self._jobs])
        atomic_write_text(self.store_path, store.model_dump_json(indent=2))

    # --- Lifecycle --------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self) -> None:
        """Load the jobs, schedule their next runs and start waiting for them.

        A one-shot job whose time passed while nothing ran it runs now; recurring jobs
        continue from now on (missed runs are skipped).
        """
        if self.running:
            return
        self._load()
        now = _now()
        for job in self._jobs:
            if not job.enabled:
                continue
            match job.schedule.kind:
                case "at" if job.state.last_run_at is None and job.schedule.at is not None:
                    job.state.next_run_at = max(job.schedule.at, now)
                case _:
                    job.state.next_run_at = job.schedule.next_run(now)
        self._save()
        self._task = asyncio.create_task(self._loop(), name=f"cron-{self.agent_name}")
        logger.info("Cron service started", agent=self.agent_name, jobs=len(self._jobs))

    async def stop(self) -> None:
        """Stop waiting for jobs (a job running now is cancelled)."""
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    async def _loop(self) -> None:
        while True:
            self._changed.clear()
            now = _now()
            due = [job for job in self._jobs if self._is_due(job, now)]
            for job in due:
                if not any(j is job for j in self._jobs) or not job.enabled:
                    continue  # Removed or disabled by an earlier job of the batch
                try:
                    await self._execute(job)
                finally:  # Also when stopped during a later job: no job runs twice
                    self._save()
            wake = self.next_wake()
            timeout = None if wake is None else max(0.0, (wake - _now()).total_seconds())
            with suppress(TimeoutError):
                await asyncio.wait_for(self._changed.wait(), timeout)

    @staticmethod
    def _is_due(job: CronJob, now: datetime) -> bool:
        return job.enabled and job.state.next_run_at is not None and job.state.next_run_at <= now

    def next_wake(self) -> datetime | None:
        """When the next job is due (None: no job is scheduled)."""
        times = [j.state.next_run_at for j in self._jobs if j.enabled and j.state.next_run_at]
        return min(times, default=None)

    async def _execute(self, job: CronJob) -> None:
        started = _now()
        logger.info("Cron: running job", job_name=job.name, job_id=job.id)
        try:
            await self.on_job(job)
        except Exception as e:
            logger.exception("Cron: job failed", job_name=job.name, job_id=job.id)
            job.state.last_status = "error"
            job.state.last_error = f"{type(e).__name__}: {e}"
        else:
            job.state.last_status = "ok"
            job.state.last_error = None
        job.state.last_run_at = started
        job.updated_at = _now()
        if job.schedule.kind == "at":
            job.state.next_run_at = None
            if job.delete_after_run:
                self._jobs = [j for j in self._jobs if j.id != job.id]
            else:
                job.enabled = False
        else:
            job.state.next_run_at = job.schedule.next_run(_now())

    def _jobs_changed(self) -> None:
        self._save()
        self._changed.set()

    # --- Jobs -------------------------------------------------------------------------

    def list_jobs(self, *, include_disabled: bool = False) -> list[CronJob]:
        """The agent's jobs, the next due first."""
        jobs = [j for j in self._jobs if include_disabled or j.enabled]
        far = datetime.max.replace(tzinfo=UTC)
        return sorted(jobs, key=lambda j: j.state.next_run_at or far)

    def get_job(self, job_id: str) -> CronJob | None:
        """The job ``job_id`` of this agent."""
        return next((job for job in self._jobs if job.id == job_id), None)

    def add_job(
        self,
        name: str,
        schedule: CronSchedule,
        prompt: str,
        *,
        deliver_to: ChatAddress | None = None,
        delete_after_run: bool = False,
    ) -> CronJob:
        """Add a job.

        Args:
            name: What the job is called
            schedule: When it runs
            prompt: What the agent is asked when it runs
            deliver_to: The chat its results go to
            delete_after_run: Remove a one-shot job once it ran (else it stays, disabled)
        """
        job = CronJob(
            id=uuid.uuid4().hex[:12],
            name=name,
            agent=self.agent_name,
            schedule=schedule,
            prompt=prompt,
            deliver_to=deliver_to,
            delete_after_run=delete_after_run,
            state=CronJobState(next_run_at=schedule.next_run(_now())),
        )
        self._jobs.append(job)
        self._jobs_changed()
        logger.info("Cron: added job", job_name=name, job_id=job.id, agent=self.agent_name)
        return job

    def remove_job(self, job_id: str) -> bool:
        """Remove a job (True if it was there)."""
        before = len(self._jobs)
        self._jobs = [job for job in self._jobs if job.id != job_id]
        if removed := len(self._jobs) < before:
            self._jobs_changed()
        return removed

    def enable_job(self, job_id: str, *, enabled: bool = True) -> CronJob | None:
        """Enable or disable a job (None: no such job)."""
        if (job := self.get_job(job_id)) is None:
            return None
        job.enabled = enabled
        job.updated_at = _now()
        job.state.next_run_at = job.schedule.next_run(_now()) if enabled else None
        self._jobs_changed()
        return job

    async def run_job(self, job_id: str, *, force: bool = False) -> bool:
        """Run a job now (a disabled one only with ``force``); True if it ran."""
        job = self.get_job(job_id)
        if job is None or (not job.enabled and not force):
            return False
        await self._execute(job)
        self._jobs_changed()
        return True
