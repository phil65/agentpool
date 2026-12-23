"""Event sources for AgentPool."""

from collections.abc import Callable
from datetime import timedelta
import inspect
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import (
    BeforeValidator,
    ConfigDict,
    Field,
    ImportString,
    field_validator,
    model_validator,
)
from schemez import Schema


if TYPE_CHECKING:
    from agentpool.messaging.events import ConnectionEventData


TriggerSessionPolicy = Literal["target", "standing", "per_event"]
"""Which session a trigger's events run in.

- ``target``: the node's own session (the default).
- ``standing``: one session for the trigger, kept and resumed (``trigger/<node>/<trigger>``).
- ``per_event``: a new session for every event.

Other than ``target`` only for agents: a team runs its members in sessions of its own.
"""


class _TriggerSession(Schema):
    session: TriggerSessionPolicy = Field(
        default="target",
        examples=["target", "standing", "per_event"],
        title="Session",
    )
    """Which session the trigger's events run in (see ``TriggerSessionPolicy``)."""


class EventSourceConfig(Schema):
    """Base configuration of event sources."""

    type: str = Field(init=False, title="Event source type")
    """Type discriminator for event sources."""

    name: str = Field(examples=["code_watcher", "daily_report"], title="Event source name")
    """Unique identifier of this event source."""

    enabled: bool = Field(default=True, title="Source enabled")
    """Whether this event source is active."""


class FileWatchConfig(EventSourceConfig):
    """Changes of files and directories."""

    model_config = ConfigDict(title="File Watch")

    type: Literal["file"] = Field("file", init=False)
    """File change events."""

    paths: list[str] = Field(
        min_length=1,
        examples=[["./src", "./docs"], ["config/settings.yaml"]],
        title="Watch paths",
    )
    """Files or directories to watch (no glob patterns). They must exist."""

    extensions: list[str] | None = Field(
        default=None, examples=[[".py", ".md"], [".yaml", ".yml"]], title="File extensions"
    )
    """Only files with these extensions."""

    ignore_paths: list[str] | None = Field(
        default=None, examples=[["./src/generated"]], title="Ignore paths"
    )
    """Files or directories to leave out (no glob patterns).

    ``.git``, ``__pycache__``, ``node_modules``, editor swap files and the like never count.
    """

    recursive: bool = Field(default=True, title="Recursive watching")
    """Whether to watch subdirectories."""

    debounce: int = Field(default=1600, gt=0, examples=[500, 3000], title="Debounce delay (ms)")
    """How long changes are collected before their events come (in milliseconds)."""

    prompt: str | None = Field(
        default=None, examples=["Review the change of {{ event.path }}"], title="Prompt template"
    )
    """Jinja2 template for the prompt, with ``event`` (``path``, ``type``, ``timestamp``)."""

    @field_validator("paths", "ignore_paths")
    @classmethod
    def _refuse_globs(cls, value: list[str] | None) -> list[str] | None:
        if globs := [path for path in value or () if "*" in path]:
            msg = f"No glob patterns, name files or directories: {', '.join(globs)}"
            raise ValueError(msg)
        return value


class TimeEventConfig(EventSourceConfig):
    """A cron schedule."""

    model_config = ConfigDict(title="Schedule")

    type: Literal["time"] = Field("time", init=False)
    """Scheduled event."""

    schedule: str = Field(
        examples=["0 9 * * 1-5", "*/30 * * * *", "0 0 * * 0"], title="Cron schedule"
    )
    """Cron expression (``0 9 * * 1-5``: weekdays at 9:00)."""

    prompt: str = Field(
        examples=["Daily status check", "Generate weekly report"], title="Trigger prompt"
    )
    """Prompt to run when the schedule fires."""

    timezone: str | None = Field(
        default=None,
        examples=["UTC", "America/New_York", "Europe/London"],
        title="Schedule timezone",
    )
    """IANA time zone of the schedule (default: the system's)."""

    skip_missed: bool = Field(default=False, title="Skip missed runs")
    """What happens to a run that was due while the machine slept.

    By default it comes right after waking up (once, however many were due). Runs due while
    the previous one is still being handled are always left out.
    """


class FunctionEventConfig(EventSourceConfig):
    """A Python function of your own.

    Either an async generator, each of whose items is an event, or any other function
    (sync or async), which is called every ``interval`` and whose result is an event.
    ``None`` and ``False`` mean that nothing happened.
    """

    model_config = ConfigDict(title="Function")

    type: Literal["function"] = Field("function", init=False)
    """Function event."""

    function: ImportString[Callable[..., Any]] = Field(
        examples=["my_package.checks:disk_almost_full"], title="Function import path"
    )
    """Import path of the function."""

    arguments: dict[str, Any] = Field(
        default_factory=dict, examples=[{"threshold": 0.9}], title="Arguments"
    )
    """Keyword arguments for the function."""

    interval: timedelta | None = Field(
        default=None, gt=timedelta(0), examples=["PT5M", 300], title="Interval"
    )
    """Wait between calls (seconds or ISO 8601), required unless ``function`` is an async
    generator. A generator that ends (or fails) starts again after it; without one, it is over.
    """

    prompt: str | None = Field(
        default=None, examples=["The disk is {{ event.data }} full"], title="Prompt template"
    )
    """Jinja2 template for the prompt, with ``event`` (``data``, ``timestamp``).

    Without one, the result as text.
    """

    @model_validator(mode="after")
    def _check_function(self) -> FunctionEventConfig:
        if inspect.isgeneratorfunction(self.function):
            raise ValueError(f"{self.name}: a generator function has to be async")
        if self.interval is None and not inspect.isasyncgenfunction(self.function):
            msg = f"{self.name}: `interval` is required (only an async generator needs none)"
            raise ValueError(msg)
        return self


class FileWatchTriggerConfig(FileWatchConfig, _TriggerSession):
    """File watch trigger."""


class TimeTriggerConfig(TimeEventConfig, _TriggerSession):
    """Scheduled (cron) trigger."""


class FunctionTriggerConfig(FunctionEventConfig, _TriggerSession):
    """Function trigger."""


ConnectionEventType = Literal[
    "message_received",
    "message_processed",
    "message_forwarded",
    "queue_filled",
    "queue_triggered",
]


class ConnectionTriggerConfig(EventSourceConfig, _TriggerSession):
    """Trigger config specifically for connection events."""

    model_config = ConfigDict(title="Connection Trigger")

    type: Literal["connection"] = Field("connection", init=False)
    """Connection event trigger."""

    source: str | None = Field(
        default=None,
        examples=["main_agent", "web_scraper", "data_processor"],
        title="Connection source",
    )
    """Connection source name."""

    target: str | None = Field(
        default=None,
        examples=["output_handler", "notification_agent"],
        title="Connection target",
    )
    """Connection to trigger."""

    event: ConnectionEventType = Field(
        examples=["message_received", "message_processed", "queue_filled"],
        title="Event type",
    )
    """Event type to trigger on."""

    condition: ConnectionEventConditionType | None = Field(default=None, title="Event condition")
    """Condition-based filter for the event."""

    async def matches_event(self, event: ConnectionEventData[Any]) -> bool:
        """Check if this trigger matches the event."""
        # First check event type
        if event.event_type != self.event:
            return False

        # Check source/target filters
        if self.source and event.connection.source.name != self.source:
            return False
        if self.target and not any(t.name == self.target for t in event.connection.targets):
            return False

        # Check condition if any
        if self.condition:
            return await self.condition.check(event)

        return True


class MCPEventTriggerConfig(EventSourceConfig, _TriggerSession):
    """Trigger on events an MCP server publishes (MCP Events extension, SEP-3415).

    The server must be one of the node's or the pool's MCP servers, with ``events: true``.
    Experimental, as the extension is.
    """

    model_config = ConfigDict(title="MCP Event Trigger")

    type: Literal["mcp_event"] = Field("mcp_event", init=False)
    """MCP event trigger."""

    server: str = Field(examples=["github", "pagerduty"], title="MCP server")
    """Name of the MCP server (its ``name``, else its client ID)."""

    event: str = Field(examples=["incident.triggered", "repo.push"], title="Event type")
    """Event type to subscribe to, as the server lists it."""

    arguments: dict[str, Any] = Field(
        default_factory=dict, examples=[{"service": "checkout"}], title="Arguments"
    )
    """Subscription arguments, matching the event type's input schema."""

    delivery: Literal["auto", "push", "poll"] = Field(default="auto", title="Delivery")
    """``auto`` uses push when the server offers it, else poll."""

    prompt: str | None = Field(
        default=None,
        examples=["New incident: {{ event.data.title }}"],
        title="Prompt template",
    )
    """Jinja2 template for the prompt, with ``event`` (``name``, ``data``, ``event_id``,
    ``timestamp``) and ``server``. Without one, the event's name and data."""

    resume: bool = Field(default=True, title="Resume after restart")
    """Keep the position in the event stream, so a restart delivers what came in meanwhile.

    Without, a subscription starts from now.
    """

    min_poll_interval: float = Field(default=1.0, gt=0, title="Minimum poll interval")
    """Shortest wait between polls in seconds (poll delivery), whatever the server suggests."""


def _reject_removed_types(value: Any) -> Any:
    match value:
        case {"type": "webhook" | "email" as removed}:
            msg = (
                f"There is no {removed!r} source any more: use an MCP server that publishes "
                "these events, with an `mcp_event` trigger"
            )
            raise ValueError(msg)
        case _:
            return value


EventConfig = Annotated[
    FileWatchTriggerConfig
    | TimeTriggerConfig
    | FunctionTriggerConfig
    | ConnectionTriggerConfig
    | MCPEventTriggerConfig,
    Field(discriminator="type"),
    BeforeValidator(_reject_removed_types),
]

PublishedSourceConfig = Annotated[
    FileWatchConfig | TimeEventConfig | FunctionEventConfig,
    Field(discriminator="type"),
    BeforeValidator(_reject_removed_types),
]
"""An event source whose events ``serve-mcp`` publishes as ``pool.event``."""

LocalSourceConfig = FileWatchConfig | TimeEventConfig | FunctionEventConfig
"""The sources agentpool runs itself (triggers and published sources)."""


class ConnectionEventCondition(Schema):
    """Base conditions specifically for connection events."""

    type: str = Field(init=False, title="Condition type")

    async def check(self, event: ConnectionEventData[Any]) -> bool:
        raise NotImplementedError


class ConnectionContentCondition(ConnectionEventCondition):
    """Simple content matching for connection events."""

    model_config = ConfigDict(title="Content Condition")

    type: Literal["content"] = Field("content", init=False)
    """Content-based trigger."""

    words: list[str] = Field(
        examples=[["error", "warning"], ["complete", "finished"], ["urgent"]],
        title="Match words",
    )
    """List of words to match."""

    mode: Literal["any", "all"] = Field(
        default="any",
        examples=["any", "all"],
        title="Matching mode",
    )
    """Matching mode."""

    async def check(self, event: ConnectionEventData[Any]) -> bool:
        if not event.message:
            return False
        text = str(event.message.content)
        match_words = all if self.mode == "all" else any
        return match_words(word in text for word in self.words)


class ConnectionJinja2Condition(ConnectionEventCondition):
    """Flexible Jinja2 condition for connection events."""

    model_config = ConfigDict(title="Jinja2 Condition")

    type: Literal["jinja2"] = Field("jinja2", init=False)
    """Jinja2-based trigger configuration."""

    template: str = Field(
        examples=[
            "{{ event.message.content | length > 100 }}",
            "{{ 'urgent' in event.message.content }}",
        ],
        title="Jinja2 condition template",
    )
    """Jinja2-Template (needs to return a "boolean" string)."""

    async def check(self, event: ConnectionEventData[Any]) -> bool:
        from jinjarope import Environment

        env = Environment()
        result = env.render_string(self.template, event=event)
        return result.strip().lower() == "true"


ConnectionEventConditionType = Annotated[
    ConnectionContentCondition | ConnectionJinja2Condition,
    Field(discriminator="type"),
]
