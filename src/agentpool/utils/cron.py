"""Cron expressions: when they fire next, also across daylight saving changes."""

from datetime import UTC, datetime, timedelta, tzinfo
from typing import override
from zoneinfo import ZoneInfo


class SystemTimezone(tzinfo):
    """The system's time zone with its daylight saving rules.

    ``datetime.astimezone()`` only attaches the current UTC offset, and a naive datetime
    leaves croniter unaware of the changes.
    """

    @override
    def utcoffset(self, dt: datetime | None) -> timedelta | None:
        return dt.replace(tzinfo=None).astimezone().utcoffset() if dt else None

    @override
    def dst(self, dt: datetime | None) -> timedelta | None:
        return None

    @override
    def tzname(self, dt: datetime | None) -> str | None:
        return dt.replace(tzinfo=None).astimezone().tzname() if dt else None

    @override
    def fromutc(self, dt: datetime) -> datetime:
        local = dt.replace(tzinfo=UTC).astimezone()
        result = local.replace(tzinfo=self, fold=0)
        # Clocks going back: the same wall time a second time
        return result if result.utcoffset() == local.utcoffset() else result.replace(fold=1)


def next_cron_run(expression: str, after: datetime, timezone: str | None = None) -> datetime:
    """The first time after ``after`` that ``expression`` fires, in UTC.

    Args:
        expression: Cron expression (``0 9 * * 1-5``)
        after: Aware datetime to start from
        timezone: IANA name of the zone the expression is read in (default: the system's)

    Raises:
        ValueError: The expression or the time zone is invalid
    """
    from croniter import croniter

    try:
        match timezone:
            case None | "":
                zone: tzinfo = SystemTimezone()
            case "UTC":  # Also without a time zone database
                zone = UTC
            case name:
                zone = ZoneInfo(name)
    except (KeyError, ValueError) as e:  # Not found, or not a name (an absolute path)
        raise ValueError(f"Unknown time zone {timezone!r}") from e
    try:
        return croniter(expression, after.astimezone(zone)).get_next(datetime).astimezone(UTC)
    except (ValueError, KeyError) as e:
        raise ValueError(f"Invalid cron expression {expression!r}: {e}") from e
