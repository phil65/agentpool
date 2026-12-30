"""Connecting: versions, tokens, origins, errors of the protocol."""

from typing import TYPE_CHECKING
from uuid import uuid4

import httpx2
import pytest
from websockets.exceptions import InvalidStatus

from agentpool import AgentPool
from agentpool_server.ahp_server import AHPServer
from agentpool_server.ahp_server.wire import (
    InvalidParamsError,
    UnsupportedVersionError,
    default_chat_uri,
    file_path,
    negotiate,
    normalize_uri,
    tool_file_uri,
)
from tests.servers.ahp_server.conftest import ROOT


if TYPE_CHECKING:
    from tests.servers.ahp_server.conftest import Serve, Served


@pytest.mark.parametrize(
    ("offered", "agreed"),
    [
        (["1.1.0"], "1.1.0"),
        (["0.9.0", "1.0.0", "1.1.0"], "1.1.0"),
        (["0.9.0"], "0.9.0"),
        (["0.9.3", "0.8.0"], "0.9.3"),
        (["1.7.2"], "1.7.2"),
    ],
)
def test_the_highest_compatible_version_is_used(offered: list[str], agreed: str) -> None:
    assert negotiate(offered) == agreed


def test_incompatible_versions_are_refused() -> None:
    with pytest.raises(UnsupportedVersionError) as error:
        negotiate(["0.8.0", "2.0.0"])
    assert error.value.data == {"supportedVersions": ["1.0.0", "0.9.0"]}
    with pytest.raises(InvalidParamsError):
        negotiate(["latest"])


def test_uris_as_vs_code_writes_them() -> None:
    assert normalize_uri("ahp-root:") == ROOT
    assert normalize_uri("helper:///abc") == "helper:/abc"
    assert normalize_uri("ahp-chat://default/abc") == "ahp-chat://default/abc"
    assert default_chat_uri("copilot:/1?") == "ahp-chat://default/Y29waWxvdDovMT8"


@pytest.mark.parametrize("uri", ["https://a/b", "file://host/a", "/a", "file:///a%00b", "file:"])
def test_only_files_of_this_machine_are_paths(uri: str) -> None:
    with pytest.raises(InvalidParamsError):
        file_path(uri)


@pytest.mark.parametrize(
    ("path", "directory", "uri"),
    [
        ("/work/a b.py", "/", "file:///work/a%20b.py"),
        ("src/a.py", "/work", "file:///work/src/a.py"),
        ("./a.py", "/work", "file:///work/a.py"),
        ("C:\\work\\a.py", "/", "file:///C:/work/a.py"),
        ("C:/work/a.py", "/", "file:///C:/work/a.py"),
        ("src\\a.py", "C:\\work", "file:///C:/work/src/a.py"),
        ("\\\\host\\share\\a.py", "/", "file://host/share/a.py"),
        ("/work/a\\b.py", "/", "file:///work/a%5Cb.py"),
    ],
)
def test_paths_of_tools_on_any_system(path: str, directory: str, uri: str) -> None:
    assert tool_file_uri(path, directory) == uri


async def test_versions_without_overlap_end_the_connection(served: Served) -> None:
    client = await served.open()
    answer = await client.call("initialize", channel=ROOT, clientId="c", protocolVersions=["7.0.0"])
    assert answer["error"]["code"] == -32005
    await client.socket.wait_closed()


async def test_requests_need_an_initialized_connection(served: Served) -> None:
    client = await served.open()
    answer = await client.call("listSessions", channel=ROOT)
    assert answer["error"]["code"] == -32600
    assert await client.request("ping", channel=ROOT) is None


async def test_errors_leave_the_connection_open(served: Served) -> None:
    client = await served.connect()
    assert (await client.call("createTerminal", channel="x:/1"))["error"]["code"] == -32601
    assert (await client.call("createSession"))["error"]["code"] == -32602
    await client.send({"method": "dispatchAction", "params": {"nonsense": True}})
    await client.send({"method": "somethingNew", "params": {}})
    assert (await client.request("listSessions", channel=ROOT))["items"] == []


async def test_an_invalid_action_is_refused(served: Served) -> None:
    client = await served.connect()
    uri = await client.create()
    for action in ({"type": "chat/unheardOf"}, {"type": "chat/turnStarted", "turnId": 1}):
        echo = await client.dispatch(default_chat_uri(uri), action)
        assert echo["rejectionReason"]
        assert echo["action"] == action
    unsupported = {"type": "chat/truncated", "turnId": "x"}
    assert (await client.dispatch(default_chat_uri(uri), unsupported))["rejectionReason"]


# --- access --------------------------------------------------------------------------------


def test_a_network_host_needs_a_token() -> None:
    with pytest.raises(ValueError, match="requires a token"):
        AHPServer(AgentPool(), host="0.0.0.0")


async def test_the_token(serve: Serve, capsys: pytest.CaptureFixture[str]) -> None:
    token, wrong = uuid4().hex, uuid4().hex  # Not in this code, which a traceback would show
    served = await serve(token=token)
    url = served.url
    for query in ("", f"?tkn={wrong}", "?tkn="):
        served.url = f"{url}/{query}"
        with pytest.raises(InvalidStatus):
            await served.open()
    for query in (f"?tkn={token}", f"?token={token}"):
        served.url = f"{url}/{query}"
        await served.connect()
    served.url = url
    await served.open(additional_headers={"Authorization": f"Bearer {token}"})
    log = capsys.readouterr().err  # Of the web server
    assert '"WebSocket /" [accepted]' in log
    assert token not in log
    assert wrong not in log


async def test_pages_of_other_sites_are_refused(serve: Serve) -> None:
    served = await serve(allowed_origins=["https://ahp.example"])
    for origin in ("https://evil.example", "null", served.url.replace("ws:", "http:")):
        with pytest.raises(InvalidStatus):
            await served.open(origin=origin)
    for origin in ("vscode-file://vscode-app", "https://ahp.example"):
        await served.open(origin=origin)


async def test_the_health_check(served: Served) -> None:
    async with httpx2.AsyncClient() as http:
        response = await http.get(served.url.replace("ws:", "http:") + "/healthz")
    assert (response.status_code, response.text) == (200, "ok")
