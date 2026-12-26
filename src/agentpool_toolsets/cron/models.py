"""Scheduled jobs of the cron toolset, as stored."""

from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AwareDatetime, BaseModel, Field, field_validator, model_validator

from agentpool.log import get_logger
from agentpool.messaging.chat_routes import ChatAddress
from agentpool.utils.cron import next_cron_run


logger = get_logger(__name__)

STORE_VERSION = 2


def _ms_to_datetime(value: object) -> datetime | None:
    return datetime.fromtimestamp(value / 1000, tz=UTC) if isinstance(value, int) else None


class CronSchedule(BaseModel):
    """When a job runs.

    - ``at``: once, at a point in time
    - ``every``: repeatedly, at a fixed interval
    - ``cron``: repeatedly, by a cron expression in a time zone (UTC without one)
    """

    kind: Literal["at", "every", "cron"]
    at: AwareDatetime | None = None
    """The time of a one-shot job."""
    every: timedelta | None = None
    """The interval of an ``every`` job."""
    expr: str | None = None
    """The cron expression of a ``cron`` job (``0 9 * * 1-5``)."""
    tz: str | None = None
    """IANA time zone the cron expression is read in (``Europe/Berlin``)."""

    @model_validator(mode="before")
    @classmethod
    def _from_v1(cls, data: Any) -> Any:
        """Read version 1 stores (millisecond timestamps)."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if (at := _ms_to_datetime(data.pop("at_ms", None))) is not None:
            data.setdefault("at", at)
        if isinstance(every_ms := data.pop("every_ms", None), int):
            data.setdefault("every", timedelta(milliseconds=every_ms))
        return data

    @field_validator("tz")
    @classmethod
    def _known_zone(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                ZoneInfo(value)
            except (ZoneInfoNotFoundError, ValueError) as e:
                msg = f"Unknown time zone {value!r}"
                raise ValueError(msg) from e
        return value

    def next_run(self, after: datetime) -> datetime | None:
        """The first run after ``after`` (None: no more runs)."""
        match self.kind:
            case "at":
                return self.at if self.at is not None and self.at > after else None
            case "every":
                if self.every is None or self.every <= timedelta(0):
                    return None
                return after + self.every
            case "cron":
                if not self.expr:
                    return None
                try:
                    return next_cron_run(self.expr, after, self.tz or "UTC")
                except ValueError:
                    logger.exception("Invalid cron expression", expr=self.expr)
                    return None

    def describe(self) -> str:
        """The schedule in words."""
        match self.kind:
            case "at":
                return f"once at {self.at.isoformat() if self.at else '?'}"
            case "every":
                return f"every {self.every}"
            case "cron":
                return f"cron {self.expr!r} ({self.tz or 'UTC'})"


class CronJobState(BaseModel):
    """What happened to a job so far."""

    next_run_at: AwareDatetime | None = None
    last_run_at: AwareDatetime | None = None
    last_status: Literal["ok", "error"] | None = None
    last_error: str | None = None
    """Why the last run failed."""
    last_delivery_error: str | None = None
    """Why the last result could not be sent to the job's chat."""
    undelivered: str | None = None
    """The last result, until a process that has the job's chat delivered it."""
    claimed_until: AwareDatetime | None = None
    """Set while the job runs. Once it passed, the run was interrupted."""
    session_id: str | None = None
    """The session the job's runs take place in (its history)."""

    @model_validator(mode="before")
    @classmethod
    def _from_v1(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        for old, new in (("next_run_at_ms", "next_run_at"), ("last_run_at_ms", "last_run_at")):
            if (value := _ms_to_datetime(data.pop(old, None))) is not None:
                data.setdefault(new, value)
        if data.get("last_status") == "skipped":
            data["last_status"] = None
        return data


class CronJob(BaseModel):
    """A scheduled prompt for one agent."""

    id: str
    name: str
    agent: str | None = None
    """The agent whose job it is (None: a version 1 job, claimed by the first agent)."""
    enabled: bool = True
    schedule: CronSchedule
    prompt: str
    """What the agent is asked when the job runs."""
    deliver_to: ChatAddress | None = None
    """The chat the result goes to (a job created in a chat of the chat server)."""
    state: CronJobState = Field(default_factory=CronJobState)
    created_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    delete_after_run: bool = False

    @model_validator(mode="before")
    @classmethod
    def _from_v1(cls, data: Any) -> Any:
        """Read version 1 jobs (``payload``, millisecond timestamps)."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        match data.pop("payload", None):
            case {"message": str(message), **rest}:
                data.setdefault("prompt", message)
                if rest.get("deliver") and rest.get("channel") and rest.get("to"):
                    address = {"channel": rest["channel"], "chat_id": str(rest["to"])}
                    data.setdefault("deliver_to", address)
            case _:
                pass
        for old, new in (("created_at_ms", "created_at"), ("updated_at_ms", "updated_at")):
            if (value := _ms_to_datetime(data.pop(old, None))) is not None:
                data.setdefault(new, value)
        return data


class CronStore(BaseModel):
    """The jobs in a store file (one file can hold the jobs of several agents)."""

    version: int = STORE_VERSION
    jobs: list[CronJob] = Field(default_factory=list)
