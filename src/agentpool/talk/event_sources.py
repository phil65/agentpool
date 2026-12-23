"""Event sources triggers run on: schedules, file changes and functions.

Everything from outside (mail, webhooks, code forges, ...) comes as MCP events instead,
see ``mcp_events``.
"""

from abc import ABC, abstractmethod
import asyncio
from contextlib import aclosing
from datetime import UTC, datetime
import inspect
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, cast, override

from pydantic import ConfigDict, Field
from schemez import Schema

from agentpool.log import get_logger
from agentpool.messaging.events import ChangeType
from agentpool.utils.cron import next_cron_run
from agentpool.utils.time_utils import get_now
from agentpool_config.events import FileWatchConfig, FunctionEventConfig, TimeEventConfig


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from types import TracebackType

    from watchfiles import Change

    from agentpool_config.events import LocalSourceConfig


logger = get_logger(__name__)

MAX_SLEEP = 60.0
"""Longest wait of a schedule in seconds before it looks at the clock again.

Timers stand still while the machine sleeps: a run due meanwhile comes at most this late.
"""


class EventData(Schema):
    """An event, as a trigger's node gets it."""

    source: str
    """Name of the trigger (or published source)."""

    timestamp: datetime = Field(default_factory=get_now)

    prompt_template: str | None = Field(default=None, exclude=True)
    """Jinja2 template for the prompt, with ``event``; else the event's own wording."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    @abstractmethod
    def describe(self) -> str:
        """The prompt without a template."""

    def to_prompt(self) -> str:
        """The prompt the triggered node runs."""
        if self.prompt_template is None:
            return self.describe()
        from jinjarope import Environment

        env = Environment(undefined="silent", trim_blocks=False)
        return env.render_string(self.prompt_template, event=self)


class FileEventData(EventData):
    """A watched file changed."""

    path: str
    type: ChangeType

    @override
    def describe(self) -> str:
        return f"File {self.type}: {self.path}"


class TimeEventData(EventData):
    """A schedule fired."""

    schedule: str
    prompt: str

    @override
    def describe(self) -> str:
        return f"Scheduled task triggered by {self.schedule}: {self.prompt}"


class FunctionEventData(EventData):
    """A function returned (or yielded) something."""

    data: Any

    @override
    def describe(self) -> str:
        return str(self.data)


class EventSource(ABC):
    """Produces events while it is entered and iterated.

    Whoever iterates ``events()`` ends it by cancelling the task that does.
    """

    @abstractmethod
    async def __aenter__(self) -> Self:
        """Prepare the source; raises if it can't work as configured."""

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Release what ``__aenter__`` set up."""
        return

    @abstractmethod
    def events(self) -> AsyncGenerator[EventData]:
        """The events, as they happen."""

    @classmethod
    def from_config(cls, config: LocalSourceConfig) -> EventSource:
        """The source ``config`` describes."""
        match config:
            case FileWatchConfig():
                return FileSource(config)
            case TimeEventConfig():
                return TimeSource(config)
            case FunctionEventConfig():
                return FunctionSource(config)


class FileSource(EventSource):
    """Changes of files and directories."""

    def __init__(self, config: FileWatchConfig) -> None:
        self.config = config

    @override
    async def __aenter__(self) -> Self:
        # watchfiles would only fail once iterated
        if missing := [p for p in self.config.paths if not Path(p).expanduser().exists()]:
            raise FileNotFoundError(f"No such file or directory to watch: {', '.join(missing)}")
        return self

    @override
    async def events(self) -> AsyncGenerator[EventData]:
        from watchfiles import DefaultFilter, awatch

        config = self.config
        # Resolved, like the watched paths: changes come with the paths they have then
        ignored = [Path(p).expanduser().resolve() for p in config.ignore_paths or ()]
        extensions = tuple(f".{e.removeprefix('.')}" for e in config.extensions or ())
        default = DefaultFilter()

        def is_wanted(change: Change, path: str) -> bool:
            if extensions and not path.endswith(extensions):
                return False
            if any(Path(path).is_relative_to(p) for p in ignored):
                return False
            return default(change, path)

        changes = awatch(
            *(Path(p).expanduser().resolve() for p in config.paths),
            watch_filter=is_wanted,
            debounce=config.debounce,
            recursive=config.recursive,
        )
        async with aclosing(changes):
            async for batch in changes:
                for change, path in sorted(batch, key=lambda entry: entry[1]):
                    yield FileEventData(
                        source=config.name,
                        path=path,
                        type=cast(ChangeType, change.raw_str()),
                        prompt_template=config.prompt,
                    )


class TimeSource(EventSource):
    """A cron schedule."""

    def __init__(self, config: TimeEventConfig) -> None:
        self.config = config

    def _next_run(self, after: datetime) -> datetime:
        return next_cron_run(self.config.schedule, after, self.config.timezone)

    @override
    async def __aenter__(self) -> Self:
        self._next_run(datetime.now(UTC))
        return self

    @override
    async def events(self) -> AsyncGenerator[EventData]:
        config = self.config
        due = self._next_run(datetime.now(UTC))
        while True:
            while (wait := (due - datetime.now(UTC)).total_seconds()) > 0:
                await asyncio.sleep(min(wait, MAX_SLEEP))
            if not config.skip_missed or -wait <= MAX_SLEEP:
                yield TimeEventData(
                    source=config.name, schedule=config.schedule, prompt=config.prompt
                )
            # From now: runs due while the last one was handled are not made up for
            due = self._next_run(datetime.now(UTC))


class FunctionSource(EventSource):
    """What a function returns when called at an interval, or an async generator yields."""

    def __init__(self, config: FunctionEventConfig) -> None:
        self.config = config

    @override
    async def __aenter__(self) -> Self:
        return self

    async def _results(self) -> AsyncGenerator[Any]:
        config = self.config
        if inspect.isasyncgenfunction(config.function):
            async with aclosing(config.function(**config.arguments)) as results:
                async for result in results:
                    yield result
            return
        if inspect.iscoroutinefunction(config.function):
            result = config.function(**config.arguments)
        else:  # May block
            result = await asyncio.to_thread(config.function, **config.arguments)
        yield await result if inspect.isawaitable(result) else result

    @override
    async def events(self) -> AsyncGenerator[EventData]:
        config = self.config
        while True:
            try:
                async with aclosing(self._results()) as results:
                    async for result in results:
                        if result is None or result is False:
                            continue
                        yield FunctionEventData(
                            source=config.name, data=result, prompt_template=config.prompt
                        )
            except Exception:
                if config.interval is None:
                    raise
                logger.exception("Trigger function failed", trigger=config.name)
            if config.interval is None:
                return
            await asyncio.sleep(config.interval.total_seconds())
