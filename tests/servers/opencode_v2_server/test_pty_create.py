"""Opening a terminal that can't be started."""

import errno
import sys
from typing import TYPE_CHECKING, Any

import pytest


if TYPE_CHECKING:
    from httpx2 import AsyncClient

    from agentpool_server.opencode_v2_server.state import ServerState


@pytest.mark.parametrize("code", [errno.ENOENT, errno.EACCES, errno.ENOTDIR])
async def test_a_program_that_cannot_be_started_is_an_invalid_request(
    client: AsyncClient, state: ServerState, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """The environment raises for a missing program, or a missing working directory."""

    class Manager:
        async def create(self, **kwargs: Any) -> None:
            raise OSError(code, "Can't start", kwargs["command"])

    monkeypatch.setattr(state.ptys, "manager", Manager)
    response = await client.post("/api/pty", json={"command": "missing", "args": ["x"]})
    assert response.status_code == 400
    assert response.json()["_tag"] == "InvalidRequestError"
    assert "missing" in response.json()["message"]
    assert not state.ptys.sessions


@pytest.mark.skipif(sys.platform == "win32", reason="exxec has no local terminals there")
@pytest.mark.parametrize("wrong", [{"args": ["a\0b"]}, {"env": {"A=B": "x"}}])
async def test_values_no_program_can_get_are_an_invalid_request(
    client: AsyncClient, state: ServerState, wrong: dict[str, Any]
) -> None:
    response = await client.post("/api/pty", json={"command": "echo", "args": ["x"], **wrong})
    assert response.status_code == 400
    assert not state.ptys.sessions
