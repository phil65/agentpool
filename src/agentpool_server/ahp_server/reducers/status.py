"""The bits of ``SessionStatus`` (sessions and chats have the same)."""

from enum import IntFlag


class Status(IntFlag):
    """What a session or chat is doing (one of the first four), and marks of the user."""

    IDLE = 1
    ERROR = 1 << 1
    IN_PROGRESS = 1 << 3
    INPUT_NEEDED = (1 << 3) | (1 << 4)
    IS_READ = 1 << 5
    IS_ARCHIVED = 1 << 6


ACTIVITY_MASK = (1 << 5) - 1
"""The bits that say what it is doing, only one value at a time."""


def with_flag(status: int, flag: Status, *, on: bool) -> int:
    """``status`` with a mark set or cleared."""
    return status | flag.value if on else status & ~flag.value


def with_activity(status: int, activity: int) -> int:
    """``status`` doing something else, its marks kept."""
    return (status & ~ACTIVITY_MASK) | activity
