"""Runs one agent's scheduled jobs and keeps them in a store file."""

import asyncio
from collections import Counter
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
import uuid

import platformdirs
from pydantic import ValidationError
from upathtools import to_upath

from agentpool.log import get_logger
from agentpool.utils.atomic_files import atomic_write_text, file_lock
from agentpool.utils.identifiers import safe_segment
from agentpool_toolsets.cron.models import CronJob, CronJobState, CronStore


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from upath import UPath

    from agentpool.messaging.chat_routes import ChatAddress
    from agentpool_toolsets.cron.models import CronSchedule


logger = get_logger(__name__)

CLAIM = timedelta(minutes=2)
"""How long a process has a job to itself unless it renews its claim (it does while it runs it)."""
RENEW_SECONDS = CLAIM.total_seconds() / 4
LOOK_AGAIN = timedelta(seconds=5)
"""When to look again whether another process is done with a due job."""
DELIVER_AGAIN = timedelta(seconds=30)
"""When to try again to deliver a result."""
MAX_DELIVERIES = 10
"""How often a process tries to deliver a result (another one, or the next start, goes on)."""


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
    by the first agent that loads the file. Another process can run an agent of the same
    name on the same file: a service only writes its changes and keeps the jobs that the
    other one added.

    A process runs each job that is due, unless the file says that another one runs it now
    (``claimed_until``, renewed while it runs) or ran it since (another ``last_run_at``).
    Nothing else counts, a later ``next_run_at`` least of all: a process that starts skips
    missed runs, but others may still have them to do. A run that ended without its
    process saying so (a crash, a stop) is made up for. In doubt a job runs twice: when
    the file can't be locked or written, or a process was asleep for longer than its claim.

    One task waits for the next due job (or a change of the jobs) and runs due jobs one
    after another through ``on_job``. ``deliver`` sends the results that wait for a chat
    (``undelivered``), which only the process with that chat can do.
    """

    def __init__(
        self,
        store_path: UPath,
        agent_name: str,
        on_job: Callable[[CronJob], Awaitable[None]],
        deliver: Callable[[CronJob], Awaitable[bool | None]] | None = None,
    ) -> None:
        """Set up the service.

        Args:
            store_path: The store file
            agent_name: The agent whose jobs it runs
            on_job: Runs a job. A result it can't deliver goes to ``job.state.undelivered``
            deliver: Tries to deliver that result: True if it did (it is cleared then),
                False if it failed, None if this process doesn't have the chat
        """
        self.store_path = store_path
        self.agent_name = agent_name
        self.on_job = on_job
        self.deliver = deliver
        self._jobs: list[CronJob] = []
        self._stored: set[str] = set()
        """IDs of ours that were in the store file: one missing there was removed elsewhere."""
        self._unsaved: set[str] = set()
        """IDs of the jobs that changed since the store file was written."""
        self._switched: set[str] = set()
        """IDs of those that were enabled or disabled here (else the file's word counts)."""
        self._removed: set[str] = set()
        """IDs of the jobs removed since the store file was written."""
        self._elsewhere: set[str] = set()
        """IDs of the due jobs that another process runs now."""
        self._deliveries: Counter[tuple[str, datetime | None]] = Counter()
        """How often delivering a result failed here (job ID, its run)."""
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
                self._unsaved.add(job.id)
            if job.agent == self.agent_name:
                jobs.append(job)
        self._jobs = jobs
        self._stored = {job.id for job in jobs}

    def _drop_removed(self, stored: list[CronJob]) -> None:
        """Forget the jobs that another process removed from the store file.

        Without a file, none was: it was deleted, not the jobs.
        """
        if not self.store_path.exists():
            self._stored.clear()
        ids = {job.id for job in stored}
        self._jobs = [job for job in self._jobs if job.id in ids or job.id not in self._stored]

    def _save(self) -> None:
        """Write the changed jobs to the store file (see :meth:`_write`)."""
        with file_lock(self.store_path):
            self._write()

    def _write(self) -> None:
        """Write the changed jobs, keeping the others in the file: agents' and processes'.

        Written atomically (temporary file + replace). If the file can't be read now (it
        is never written half, so another program changed it), nothing is written: the
        jobs stay in memory and the next save tries again, instead of dropping the other
        agents' jobs. The same if it can't be written.
        """
        try:
            stored = self._read_store().jobs
        except StoreUnreadableError:
            logger.exception("Cron jobs not saved", agent=self.agent_name)
            return
        self._drop_removed(stored)
        changed = {job.id: job for job in self._jobs if job.id in self._unsaved}
        for job in stored:
            mine = changed.get(job.id)
            if mine and mine.enabled != job.enabled and job.id not in self._switched:
                mine.enabled = job.enabled  # Another process switched it, maybe while it ran
                mine.state.next_run_at = job.state.next_run_at
        jobs = [changed.get(job.id, job) for job in stored if job.id not in self._removed]
        known = {job.id for job in stored}
        jobs.extend(job for job in self._jobs if job.id not in known)
        try:
            atomic_write_text(self.store_path, CronStore(jobs=jobs).model_dump_json(indent=2))
        except OSError:
            logger.exception("Cron jobs not saved", agent=self.agent_name)
            return
        self._stored = {job.id for job in self._jobs}
        self._unsaved.clear()
        self._switched.clear()
        self._removed.clear()

    # --- Lifecycle --------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self) -> None:
        """Load the jobs, schedule their next runs and start waiting for them.

        A one-shot job whose time passed while nothing ran it runs now, and so does a job
        whose last run was interrupted; recurring jobs continue (missed runs are skipped).
        """
        if self.running:
            return
        with file_lock(self.store_path):
            self._load()
            now = _now()
            for job in self._jobs:
                if not job.enabled:
                    continue
                if job.state.claimed_until is not None:
                    job.state.next_run_at = now  # Not finished: ours if nobody runs it now
                    continue
                match job.schedule.kind:
                    case "at" if job.state.last_run_at is None and job.schedule.at is not None:
                        job.state.next_run_at = max(job.schedule.at, now)
                    case "every" if self._is_ahead(job, now):
                        pass  # Another process may wait for it: don't put it off
                    case _:
                        job.state.next_run_at = job.schedule.next_run(now)
                self._unsaved.add(job.id)
            self._write()
        self._task = asyncio.create_task(self._loop(), name=f"cron-{self.agent_name}")
        logger.info("Cron service started", agent=self.agent_name, jobs=len(self._jobs))

    @staticmethod
    def _is_ahead(job: CronJob, now: datetime) -> bool:
        """Whether the stored next run of an ``every`` job is one of its schedule."""
        upcoming, latest = job.state.next_run_at, job.schedule.next_run(now)
        return upcoming is not None and latest is not None and now < upcoming <= latest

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
            self._elsewhere.clear()
            now = _now()
            due = [job for job in self._jobs if self._is_due(job, now)]
            for job in due:
                if not any(j is job for j in self._jobs) or not job.enabled:
                    continue  # Removed or disabled by an earlier job of the batch
                if not self._claim(job):
                    continue  # Removed, disabled or run by another process
                renewing = asyncio.create_task(self._renew(job))
                try:
                    await self._execute(job)
                finally:  # Also when stopped during a later job: no job runs twice
                    renewing.cancel()
                    if job.state.claimed_until is not None:  # Stopped: free for the others
                        job.state.claimed_until = _now()
                    self._unsaved.add(job.id)
                    self._save()
            await self._deliver_waiting()
            wake = self._next_look()
            timeout = None if wake is None else max(0.0, (wake - _now()).total_seconds())
            with suppress(TimeoutError):
                await asyncio.wait_for(self._changed.wait(), timeout)

    def _next_look(self) -> datetime | None:
        """When there is something to do next (None: nothing without a change)."""
        now = _now()
        times = [
            now + LOOK_AGAIN if job.id in self._elsewhere else job.state.next_run_at
            for job in self._jobs
            if job.enabled and job.state.next_run_at
        ]
        if any(self._waits_for_delivery(job) for job in self._jobs):
            times.append(now + DELIVER_AGAIN)
        return min(times, default=None)

    @staticmethod
    def _is_due(job: CronJob, now: datetime) -> bool:
        return job.enabled and job.state.next_run_at is not None and job.state.next_run_at <= now

    def next_wake(self) -> datetime | None:
        """When the next job is due (None: no job is scheduled)."""
        times = [j.state.next_run_at for j in self._jobs if j.enabled and j.state.next_run_at]
        return min(times, default=None)

    def _claim(self, job: CronJob) -> bool:
        """Whether to run a due job here: not if another process runs it, or did since.

        The file then says so for the others, until the run ended or the claim ran out.
        """
        with file_lock(self.store_path):
            try:
                stored = self._read_store().jobs
            except StoreUnreadableError:
                return True  # As without other processes; saving logs the error
            self._drop_removed(stored)
            if self.get_job(job.id) is None:
                return False
            now = _now()
            other = next((j for j in stored if j.id == job.id), None)
            if other is not None:
                claimed = other.state.claimed_until
                # One far ahead is no claim of a running process: a clock was set back
                if claimed is not None and now < claimed <= now + 2 * CLAIM:
                    self._elsewhere.add(job.id)
                    return False
                if job.id not in self._unsaved:
                    ran = other.state.last_run_at != job.state.last_run_at
                    job.enabled, job.state = other.enabled, other.state
                    done = ran and claimed is None and not self._is_due(job, now)
                    if done or not job.enabled:
                        return False
            job.state.claimed_until = now + CLAIM
            self._unsaved.add(job.id)
            self._write()
        return True

    async def _renew(self, job: CronJob) -> None:
        """Keep the claim on a job while it runs."""
        while True:
            await asyncio.sleep(RENEW_SECONDS)
            job.state.claimed_until = _now() + CLAIM
            self._unsaved.add(job.id)
            self._save()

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
        job.state.claimed_until = None
        job.updated_at = _now()
        if job.schedule.kind == "at":
            job.state.next_run_at = None
            job.enabled = False
            self._switched.add(job.id)
            self._clean_up(job)
        else:
            job.state.next_run_at = job.schedule.next_run(_now())
        self._unsaved.add(job.id)  # Not before: it may have been saved during the run

    def _clean_up(self, job: CronJob) -> None:
        """Remove a one-shot job that is done, its result delivered."""
        done = job.schedule.kind == "at" and not job.enabled and job.state.undelivered is None
        if done and job.delete_after_run:
            self._jobs = [j for j in self._jobs if j.id != job.id]
            self._removed.add(job.id)

    def _waits_for_delivery(self, job: CronJob) -> bool:
        """Whether to try (again) to deliver a job's result."""
        return (
            self.deliver is not None
            and job.state.undelivered is not None
            and self._deliveries[job.id, job.state.last_run_at] < MAX_DELIVERIES
        )

    async def _deliver_waiting(self) -> None:
        """Deliver the results that no process could deliver when they were made."""
        for job in [job for job in self._jobs if self._waits_for_delivery(job)]:
            assert self.deliver is not None
            match await self.deliver(job):
                case True:
                    self._save_delivered(job)
                case False:
                    self._deliveries[job.id, job.state.last_run_at] += 1

    def _save_delivered(self, job: CronJob) -> None:
        """Note in the file that a job's result was delivered.

        Only that: another process may run the job now, or have left the next result.
        """
        with file_lock(self.store_path):
            with suppress(StoreUnreadableError):  # Saving logs it
                other = next((j for j in self._read_store().jobs if j.id == job.id), None)
                if other is not None and job.id not in self._unsaved:
                    if other.state.last_run_at == job.state.last_run_at:
                        other.state.undelivered = other.state.last_delivery_error = None
                    job.enabled, job.state = other.enabled, other.state
            self._clean_up(job)
            self._unsaved.add(job.id)
            self._write()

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
        self._unsaved.add(job.id)
        self._jobs_changed()
        logger.info("Cron: added job", job_name=name, job_id=job.id, agent=self.agent_name)
        return job

    def remove_job(self, job_id: str) -> bool:
        """Remove a job (True if it was there)."""
        before = len(self._jobs)
        self._jobs = [job for job in self._jobs if job.id != job_id]
        if removed := len(self._jobs) < before:
            self._removed.add(job_id)
            self._jobs_changed()
        return removed

    def enable_job(self, job_id: str, *, enabled: bool = True) -> CronJob | None:
        """Enable or disable a job (None: no such job)."""
        if (job := self.get_job(job_id)) is None:
            return None
        with file_lock(self.store_path):
            with suppress(StoreUnreadableError):  # Saving logs it
                other = next((j for j in self._read_store().jobs if j.id == job_id), None)
                if other is not None and job_id not in self._unsaved:
                    job.state = other.state  # Another process may run it now: keep its claim
            job.enabled = enabled
            job.updated_at = _now()
            job.state.next_run_at = job.schedule.next_run(_now()) if enabled else None
            self._unsaved.add(job_id)
            self._switched.add(job_id)
            self._write()
        self._changed.set()
        return job

    async def run_job(self, job_id: str, *, force: bool = False) -> bool:
        """Run a job now (a disabled one only with ``force``); True if it ran."""
        job = self.get_job(job_id)
        if job is None or (not job.enabled and not force):
            return False
        await self._execute(job)
        self._jobs_changed()
        return True
