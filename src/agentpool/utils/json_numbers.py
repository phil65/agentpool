"""Whole numbers in JSON for clients that tell integers and floats apart."""

from typing import Any


MAX_SAFE_INTEGER = 2**53 - 1
"""The largest integer up to which floats (JavaScript's numbers) hold every integer."""


def integral_numbers(value: Any) -> Any:
    """JSON data with whole floats as integers (``9472``, not ``9472.0``), as JavaScript has it.

    Specs written for JavaScript type counts, times and sequence numbers as ``number``, so
    their generated models hold floats. Clients read them as integers only: OpenCode Desktop
    shows ``9472.0`` as 0, AHP's Rust client fails to parse it.
    """
    match value:
        case dict():
            return {key: integral_numbers(item) for key, item in value.items()}
        case list():
            return [integral_numbers(item) for item in value]
        case float() if value.is_integer() and abs(value) <= MAX_SAFE_INTEGER:
            return int(value)
        case _:
            return value
