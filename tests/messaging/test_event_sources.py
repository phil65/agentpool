"""The event sources of triggers: schedules, file changes and functions."""

import asyncio
from datetime import UTC, datetime, timedelta
import os
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING, Any, override
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import TypeAdapter, ValidationError
import pytest

from agentpool.talk import event_sources
from agentpool.talk.event_sources import EventSource, FileEventData
from agentpool.utils.cron import SystemTimezone, next_cron_run
from agentpool_config.events import (
    EventConfig,
    FileWatchTriggerConfig,
    FunctionEventConfig,
    PublishedSourceConfig,
    TimeEventConfig,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from datetime import tzinfo

    from agentpool.talk.event_sources import EventData
    from agentpool_config.events import LocalSourceConfig

BERLIN = ZoneInfo("Europe/Berlin")


async def _take(config: LocalSourceConfig, count: int) -> list[EventData]:
    events: list[EventData] = []
    async with asyncio.timeout(20), EventSource.from_config(config) as source:
        async for event in source.events():
            events.append(event)
            if len(events) == count:
                break
    return events


# --- Schedules ---------------------------------------------------------------------------


class _Clock:
    """Replaces the clock of the sources: sleeping advances it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, start: datetime) -> None:
        clock = self
        self.timestamp = start.timestamp()
        self.asleep = 0.0
        """Added to the next sleep: the machine was suspended."""

        class FakeDatetime(datetime):
            @classmethod
            @override
            def now(cls, tz: tzinfo | None = None) -> Any:
                return datetime.fromtimestamp(clock.timestamp, tz)

        class FakeAsyncio:
            @staticmethod
            async def sleep(delay: float) -> None:
                clock.timestamp += delay + clock.asleep
                clock.asleep = 0.0

        monkeypatch.setattr(event_sources, "datetime", FakeDatetime)
        monkeypatch.setattr(event_sources, "asyncio", FakeAsyncio)


async def _fire_times(clock: _Clock, count: int, **kwargs: Any) -> list[str]:
    config = TimeEventConfig(name="t", prompt="x", timezone="Europe/Berlin", **kwargs)
    times: list[str] = []
    async with EventSource.from_config(config) as source:
        async for _ in source.events():
            times.append(datetime.fromtimestamp(clock.timestamp, BERLIN).strftime("%d. %H:%M:%S"))
            if len(times) == count:
                break
    return times


@pytest.mark.parametrize("skip_missed", [False, True])
@pytest.mark.parametrize(
    ("start", "expected"),
    [
        (datetime(2026, 3, 28, 12, tzinfo=BERLIN), ["29. 09:00:00", "30. 09:00:00"]),
        (datetime(2026, 10, 24, 12, tzinfo=BERLIN), ["25. 09:00:00", "26. 09:00:00"]),
    ],
)
async def test_a_schedule_keeps_its_time_across_dst_changes(
    monkeypatch: pytest.MonkeyPatch, start: datetime, expected: list[str], skip_missed: bool
) -> None:
    clock = _Clock(monkeypatch, start)
    assert await _fire_times(clock, 2, schedule="0 9 * * *", skip_missed=skip_missed) == expected


@pytest.mark.parametrize(
    ("skip_missed", "expected"),
    [(False, ["10. 12:00:30", "11. 09:00:00"]), (True, ["11. 09:00:00", "12. 09:00:00"])],
)
async def test_a_run_missed_while_the_machine_slept(
    monkeypatch: pytest.MonkeyPatch, skip_missed: bool, expected: list[str]
) -> None:
    clock = _Clock(monkeypatch, datetime(2026, 6, 10, 8, 59, 30, tzinfo=BERLIN))
    clock.asleep = timedelta(hours=3, seconds=30).total_seconds()
    times = await _fire_times(clock, 2, schedule="0 9 * * *", skip_missed=skip_missed)
    assert times == expected


async def test_a_schedules_prompt() -> None:
    config = TimeEventConfig(name="t", schedule="* * * * * *", prompt="Go")
    [event] = await _take(config, 1)
    assert event.to_prompt() == "Scheduled task triggered by * * * * * *: Go"


@pytest.mark.parametrize("kwargs", [{"schedule": "nope"}, {"timezone": "Mars/Base"}])
async def test_a_wrong_schedule_fails_at_the_start(kwargs: dict[str, str]) -> None:
    config = TimeEventConfig.model_validate({
        "name": "t",
        "prompt": "x",
        "schedule": "0 9 * * *",
        **kwargs,
    })
    with pytest.raises(ValueError, match=r"nope|Mars/Base"):
        await EventSource.from_config(config).__aenter__()


@pytest.fixture
def berlin_system_timezone(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    if sys.platform == "win32":
        pytest.skip("No time.tzset on Windows")
    previous = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "Europe/Berlin")
    time.tzset()
    yield
    if previous is None:
        monkeypatch.delenv("TZ")
    else:
        monkeypatch.setenv("TZ", previous)
    time.tzset()


@pytest.mark.usefixtures("berlin_system_timezone")
def test_the_system_timezone_follows_its_dst_rules() -> None:
    for month, day in [(3, 28), (10, 24)]:
        after = datetime(2026, month, day, 12, tzinfo=UTC)
        for expression in ("0 9 * * *", "30 2 * * *", "*/20 * * * *"):
            expected = next_cron_run(expression, after, "Europe/Berlin")
            assert next_cron_run(expression, after) == expected
    hours = [datetime(2026, 10, 25, h, 30, tzinfo=UTC) for h in range(3)]
    offsets = [h.astimezone(SystemTimezone()).utcoffset() for h in hours]
    assert offsets == [timedelta(hours=2), timedelta(hours=1), timedelta(hours=1)]
    assert [h.astimezone(SystemTimezone()).astimezone(UTC) for h in hours] == hours


def test_utc_needs_no_time_zone_database(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> None:
        raise ZoneInfoNotFoundError(name)

    monkeypatch.setattr("agentpool.utils.cron.ZoneInfo", missing)
    after = datetime(2026, 1, 1, tzinfo=UTC)
    assert next_cron_run("0 9 * * *", after, "UTC") == after + timedelta(hours=9)


# --- Files -------------------------------------------------------------------------------


async def test_file_changes_with_extension_filter_and_prompt(tmp_path: Path) -> None:
    (tmp_path / "skip").mkdir()
    config = FileWatchTriggerConfig(
        name="w",
        paths=[str(tmp_path)],
        extensions=["py"],
        ignore_paths=[str(tmp_path / "skip")],
        debounce=50,
        prompt="{{ event.type }}: {{ event.path }}",
    )
    task = asyncio.create_task(_take(config, 1))
    await asyncio.sleep(0.5)  # The watch is set up
    (tmp_path / "skip" / "a.py").write_text("x")
    (tmp_path / "note.txt").write_text("x")
    (tmp_path / "b.py").write_text("x")
    [event] = await task
    kind, _, path = event.to_prompt().partition(": ")
    assert kind in ("added", "modified")  # macOS may merge the two
    assert path.endswith("b.py")


async def test_ignored_paths_below_a_symlink(tmp_path: Path) -> None:
    """Watched and ignored paths may be spelled differently than the changes' paths."""
    (tmp_path / "v2" / "gen").mkdir(parents=True)
    try:
        (tmp_path / "current").symlink_to(tmp_path / "v2", target_is_directory=True)
    except OSError:
        pytest.skip("No permission for symlinks (Windows)")
    current = tmp_path / "current"
    ignored = [str(current / ".." / "current" / "gen")]
    config = FileWatchTriggerConfig(
        name="w", paths=[str(current)], ignore_paths=ignored, debounce=50
    )
    changed: list[str] = []

    async def watch() -> None:
        async with EventSource.from_config(config) as source:
            async for event in source.events():
                assert isinstance(event, FileEventData)
                changed.append(Path(event.path).name)
                if changed[-1] == "general.py":
                    return

    task = asyncio.create_task(watch())
    await asyncio.sleep(0.5)  # The watch is set up
    (current / "gen" / "a.py").write_text("x")
    await asyncio.sleep(0.3)
    (current / "general.py").write_text("x")
    await asyncio.wait_for(task, 20)
    # macOS also reports what happened shortly before: the watched directory was created
    assert set(changed) - {"v2"} == {"general.py"}


async def test_a_missing_path_fails_at_the_start(tmp_path: Path) -> None:
    config = FileWatchTriggerConfig(name="w", paths=[str(tmp_path / "src")])
    with pytest.raises(FileNotFoundError, match="src"):
        await EventSource.from_config(config).__aenter__()


@pytest.mark.parametrize("paths", [{"paths": ["src/*.py"]}, {"ignore_paths": ["**/gen"]}])
def test_glob_patterns_are_refused(paths: dict[str, list[str]]) -> None:
    with pytest.raises(ValidationError, match="No glob patterns"):
        FileWatchTriggerConfig.model_validate({"name": "w", "paths": ["src"], **paths})


# --- Functions ---------------------------------------------------------------------------

calls: list[Any] = []


@pytest.fixture(autouse=True)
def _no_calls() -> None:
    calls.clear()


def check(value: str = "x") -> str | None:
    calls.append(value)
    match len(calls):
        case 1:
            return None
        case 2:
            raise RuntimeError("try again")
        case count:
            return f"{value}{count}"


async def check_async() -> dict[str, int] | bool:
    calls.append(None)
    return {"n": len(calls)} if len(calls) > 1 else False


async def items() -> AsyncIterator[int]:
    calls.append(None)
    for number in range(2):
        yield number


def sync_items() -> Iterator[int]:
    yield 1


def _function(function: Any, **kwargs: Any) -> FunctionEventConfig:
    path = f"{__name__}:{function.__name__}"
    return FunctionEventConfig.model_validate({"name": "f", "function": path, **kwargs})


async def test_a_function_fires_on_results_and_survives_errors() -> None:
    config = _function(
        check, interval=0.01, arguments={"value": "v"}, prompt="Got {{ event.data }}"
    )
    events = await _take(config, 2)
    assert [e.to_prompt() for e in events] == ["Got v3", "Got v4"]


async def test_an_async_function() -> None:
    [event] = await _take(_function(check_async, interval=0.01), 1)
    assert event.to_prompt() == "{'n': 2}"


async def test_an_async_generator_with_and_without_interval() -> None:
    once = await _take(_function(items), 5)
    assert [e.to_prompt() for e in once] == ["0", "1"]
    again = await _take(_function(items, interval=0.01), 4)
    assert [e.to_prompt() for e in again] == ["0", "1", "0", "1"]


def test_a_function_that_can_not_work_is_refused() -> None:
    with pytest.raises(ValidationError, match="`interval` is required"):
        _function(check)
    with pytest.raises(ValidationError, match="has to be async"):
        _function(sync_items, interval=1)


# --- Config ------------------------------------------------------------------------------


@pytest.mark.parametrize("union", [EventConfig, PublishedSourceConfig])
@pytest.mark.parametrize("kind", ["webhook", "email"])
def test_removed_sources_point_to_mcp_events(union: Any, kind: str) -> None:
    with pytest.raises(ValidationError, match="mcp_event"):
        TypeAdapter(union).validate_python({"type": kind, "name": "x"})
