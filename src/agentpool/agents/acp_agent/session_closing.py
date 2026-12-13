"""Which ACP sessions of an agent can be closed: idle ones of tasks beyond a limit.

Each task on an ACP agent runs in an ACP session of its own, which the agent keeps until it
is closed (some run a process for each). A closed one is resumed when its task continues,
so only agents that can do both (:class:`InitializeTap`) have sessions closed.
"""

import json
from typing import TYPE_CHECKING, Any

from aclientp.v1_compat import is_v1_initialize_result
from anyio.abc import ByteReceiveStream


if TYPE_CHECKING:
    from collections.abc import Iterable

    from agentpool.agents.acp_agent.session_state import ACPSessionState


def sessions_to_close(
    idle: Iterable[ACPSessionState], *, limit: int, open_count: int, gone: set[str]
) -> list[ACPSessionState]:
    """The sessions to close of the ``idle`` ones of tasks.

    Args:
        idle: Sessions of tasks nothing runs in
        limit: How many sessions of tasks stay open (more if they aren't idle)
        open_count: How many are open, idle or not
        gone: ACP session IDs whose task can't be continued: closed whatever the limit
    """
    by_age = sorted(idle, key=lambda state: state.last_used)
    closing = [state for state in by_age if state.session_id in gone]
    kept = [state for state in by_age if state.session_id not in gone]
    excess = open_count - len(closing) - limit
    return [*closing, *kept[: max(excess, 0)]]


class InitializeTap(ByteReceiveStream):
    """Passes an agent's output on, and notes what it says about sessions on ``initialize``.

    Closing and resuming sessions is part of ACP v2, but optional in v1. The v1 adapter
    doesn't tell: it answers ``session/close`` itself for an agent without it.
    """

    def __init__(self, inner: ByteReceiveStream) -> None:
        self._inner = inner
        self._line: bytearray | None = bytearray()
        """The line being received, until the result arrived."""
        self.reopens_sessions = False
        """Whether the agent closes sessions and resumes closed ones."""

    async def receive(self, max_bytes: int = 65536) -> bytes:
        data = await self._inner.receive(max_bytes)
        if self._line is not None:
            self._line += data
            *lines, rest = self._line.split(b"\n")
            self._line = bytearray(rest)
            for line in lines:
                if (result := _initialize_result(bytes(line))) is not None:
                    self.reopens_sessions = _reopens_sessions(result)
                    self._line = None
                    break
        return data

    def finish(self) -> bool:
        """Stop looking (the agent answered); returns ``reopens_sessions``."""
        self._line = None
        return self.reopens_sessions

    async def aclose(self) -> None:
        await self._inner.aclose()


def _initialize_result(line: bytes) -> dict[str, Any] | None:
    """The result in ``line``, if it is the response to ``initialize``."""
    try:
        message = json.loads(line)
    except ValueError:  # Not JSON, e.g. what a package runner prints
        return None
    result = message.get("result") if isinstance(message, dict) else None
    # An integer in ACP: MCP, whose servers' output could end up here, has date strings
    if isinstance(result, dict) and isinstance(result.get("protocolVersion"), int):
        return result
    return None


def _reopens_sessions(result: dict[str, Any]) -> bool:
    if not is_v1_initialize_result(result):
        return True
    capabilities = _section(result, "agentCapabilities", "capabilities")
    session = _section(capabilities, "sessionCapabilities", "session_capabilities")
    resumes = _section_value(capabilities, "loadSession", "load_session"), session.get("resume")
    return any(map(_supported, resumes)) and _supported(session.get("close"))


def _supported(capability: object) -> bool:
    """Whether a capability is there: ``true`` or an object (as the v1 adapter reads it)."""
    return capability is True or isinstance(capability, dict)


def _section_value(data: dict[str, Any], *keys: str) -> Any:
    return next((data[key] for key in keys if data.get(key) is not None), None)


def _section(data: dict[str, Any], *keys: str) -> dict[str, Any]:
    value = _section_value(data, *keys)
    return value if isinstance(value, dict) else {}
