"""Reading a T3 Code environment's threads over its MCP endpoint (``pyt3client``).

Shared by the T3 agent (its sessions are threads) and the T3 storage provider (threads as
conversation history): signing in, finding a project, listing threads and reading their
messages.
"""

from datetime import UTC, datetime
from pathlib import PurePath, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Literal

from agentpool.messaging import ChatMessage
from agentpool.utils.time_utils import get_now


if TYPE_CHECKING:
    from pyt3client import T3Client
    from pyt3client.tools import (
        ProjectListInput,
        ThreadListInput,
        ThreadListOutputThreadsItem,
        ThreadReadInput,
        ThreadReadOutput,
        ThreadReadOutputThread,
    )

    from agentpool.agents.t3_agent.items import DatedItem


READ_PAGE_SIZE = 100
"""Items per ``t3_thread_read`` call (T3's maximum)."""

LIST_PAGE_SIZE = 100
"""Threads per ``t3_thread_list`` call."""

MAX_ITEM_CHARS = 20_000
"""Text read per item; T3 cuts each read at about 30,000 characters in all."""

MESSAGE_ITEM_TYPES = frozenset({"user_message", "assistant_message"})
"""Item types that are the conversation (the ``messages`` view's)."""


def server_path(text: str) -> PurePath | None:
    r"""``text`` as an absolute path on the T3 host, or None if it is no absolute path.

    Paths keep the flavor they are written in, whatever this machine runs: ``/srv/app``
    is POSIX, ``C:\src\app`` a Windows path (compared case-insensitively). ``~`` is not
    expanded: the T3 host's home folder is unknown here.
    """
    if text.startswith("/"):
        return PurePosixPath(text)
    windows = PureWindowsPath(text)
    return windows if windows.is_absolute() else None


def connect(*, url: str | None, token: str | None, login: str | None, client_name: str) -> T3Client:
    """A client of the environment: ``url`` with ``token``, else the saved sign-in ``login``.

    Raises:
        RuntimeError: Without a usable saved sign-in (missing or expired)
    """
    from pyt3client import CredentialStore, StoreError, T3Client, select_sign_in

    if url is not None and token is not None:
        return T3Client(url, token, client_name=client_name)
    try:
        _, saved = select_sign_in(CredentialStore().load(), login)
    except StoreError as exc:
        msg = f"T3 sign-in {login!r}: {exc} (sign in with `pyt3 login`)"
        raise RuntimeError(msg) from exc
    if saved.is_expired:
        msg = f"T3 sign-in {login!r} expired; sign in again with `pyt3 login`"
        raise RuntimeError(msg)
    return T3Client.from_credentials(saved, client_name=client_name)


async def resolve_project(client: T3Client, project: str) -> str:
    """The project id: ``project`` as given, or the project in that folder on the T3 host.

    Raises:
        RuntimeError: If no project has that folder
    """
    from pyt3client.tools import PROJECT_LIST

    if (folder := server_path(project)) is None:
        return project
    cursor: int | None = None
    while True:
        params: ProjectListInput = {"limit": 100}
        if cursor is not None:
            params["cursor"] = cursor
        page = await client.call(PROJECT_LIST, params)
        for listed in page["projects"]:
            if server_path(listed["workspaceRoot"]) == folder:
                return listed["id"]
        if page["nextCursor"] is None:
            break
        cursor = page["nextCursor"]
    msg = f"No T3 project in {project!r} (add it in T3 Code first)"
    raise RuntimeError(msg)


async def project_folders(client: T3Client) -> dict[str, str]:
    """Each project's folder on the T3 host, by project id."""
    from pyt3client.tools import PROJECT_LIST

    folders: dict[str, str] = {}
    cursor: int | None = None
    while True:
        params: ProjectListInput = {"limit": 100}
        if cursor is not None:
            params["cursor"] = cursor
        page = await client.call(PROJECT_LIST, params)
        folders.update({project["id"]: project["workspaceRoot"] for project in page["projects"]})
        if page["nextCursor"] is None:
            return folders
        cursor = page["nextCursor"]


async def read_thread(client: T3Client, thread_id: str) -> ThreadReadOutputThread:
    """A thread's details (title, project, times), without its items."""
    from pyt3client.tools import THREAD_READ

    params: ThreadReadInput = {
        "threadId": thread_id,
        "view": "messages",
        "afterPosition": -1,
        "limit": 1,
    }
    return (await client.call(THREAD_READ, params))["thread"]


async def list_threads(
    client: T3Client, *, project_id: str | None, limit: int | None = None
) -> list[ThreadListOutputThreadsItem]:
    """The threads of ``project_id`` (None: of every project), newest first, all pages."""
    from pyt3client.tools import THREAD_LIST

    threads: list[ThreadListOutputThreadsItem] = []
    cursor: int | None = None
    while limit is None or len(threads) < limit:
        page_size = LIST_PAGE_SIZE if limit is None else min(LIST_PAGE_SIZE, limit - len(threads))
        params: ThreadListInput = {"limit": page_size}
        if project_id is None:
            params["allProjects"] = True
        else:
            params["projectId"] = project_id
        if cursor is not None:
            params["cursor"] = cursor
        page = await client.call(THREAD_LIST, params)
        threads.extend(page["threads"])
        if page["nextCursor"] is None or not page["threads"]:
            break
        cursor = page["nextCursor"]
    return threads


def read_input(
    thread_id: str, after: int, view: Literal["activity", "messages"]
) -> ThreadReadInput:
    """One page of ``thread_id``'s items after position ``after``."""
    return {
        "threadId": thread_id,
        "view": view,
        "afterPosition": after,
        "limit": READ_PAGE_SIZE,
        "maxCharsPerItem": MAX_ITEM_CHARS,
    }


async def read_items(
    client: T3Client,
    thread_id: str,
    after: int,
    view: Literal["activity", "messages"] = "activity",
) -> ThreadReadOutput:
    """The thread's items after position ``after``, oldest first, all pages in one result.

    ``activity`` has every item, ``messages`` only the user's and the agent's messages.
    Messages are whole, other items can be cut off (``textTruncated``).
    ``nextPosition`` is the position of a page's last item: the next page starts after it.
    """
    from pyt3client.tools import THREAD_READ

    read = await client.call(THREAD_READ, read_input(thread_id, after, view))
    items = read["items"]
    while read["hasMore"] and read["nextPosition"] is not None:
        read = await client.call(THREAD_READ, read_input(thread_id, read["nextPosition"], view))
        items += read["items"]
    for item in items:
        if item["type"] in MESSAGE_ITEM_TYPES and item.get("textTruncated"):
            item["text"] = await _whole_text(client, thread_id, item)
    read["items"] = items
    return read


async def _whole_text(client: T3Client, thread_id: str, item: DatedItem) -> str:
    """The text of an item that a read has cut off."""
    from pyt3client.tools import THREAD_READ

    text = item.get("text") or ""
    offset = item.get("nextTextOffset")
    while offset is not None:
        params: ThreadReadInput = {
            "threadId": thread_id,
            "itemId": item["itemId"],
            "textOffset": offset,
            "maxCharsPerItem": MAX_ITEM_CHARS,
        }
        read = await client.call(THREAD_READ, params)
        part = next((part for part in read["items"] if part["itemId"] == item["itemId"]), None)
        if part is None or not (more := part.get("text")):
            break
        text += more
        offset = part.get("nextTextOffset") if part.get("textTruncated") else None
    return text


async def read_messages(
    client: T3Client, thread_id: str, *, session_id: str, agent_name: str
) -> list[ChatMessage[str]]:
    """The conversation of a thread: its user and assistant messages, oldest first."""
    read = await read_items(client, thread_id, -1, view="messages")
    return [
        history_message(item, session_id, agent_name)
        for item in read["items"]
        if item["type"] in MESSAGE_ITEM_TYPES
    ]


def history_message(item: DatedItem, session_id: str, agent_name: str) -> ChatMessage[str]:
    """A user or assistant message of a thread as a chat message.

    It carries its model message: servers replay those to clients that load the session.
    """
    from pydantic_ai import ModelRequest, ModelResponse, TextPart, UserPromptPart

    text = item.get("text") or ""
    when = timestamp(item["updatedAt"])
    if item["type"] == "user_message":
        request = ModelRequest(parts=[UserPromptPart(content=text, timestamp=when)])
        return ChatMessage[str](
            content=text, role="user", session_id=session_id, messages=[request], timestamp=when
        )
    response = ModelResponse(parts=[TextPart(content=text)], timestamp=when)
    return ChatMessage[str](
        content=text,
        role="assistant",
        name=agent_name,
        session_id=session_id,
        messages=[response],
        timestamp=when,
    )


def timestamp(value: str | None) -> datetime:
    """An ISO timestamp of T3 (UTC when it names no zone), now when T3 sent none."""
    if value is None:
        return get_now()
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
