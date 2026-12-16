"""Antigravity's conversations on disk: which there are, and where their transcripts are.

An app data directory (``~/.gemini/antigravity`` of the desktop app, ``~/.gemini/antigravity-cli``
of the ``agy`` CLI) holds:

- ``conversation_summaries.db``: SQLite, one row per conversation (title, preview of the
  first request, workspaces, step count, times, parent conversation). The desktop app's index
  also lists the CLI's conversations, and the CLI's some of the desktop app's.
- ``brain/<id>/.system_generated/logs/transcript.jsonl`` and ``transcript_full.jsonl``: the
  conversation's steps (see ``transcript``). A conversation without steps has none, and
  neither have conversations of old versions (``conversations/<id>.pb``).
- ``conversations/<id>.db``: the trajectory, which only the harness reads.

A conversation run through the Antigravity SDK keeps its trajectory elsewhere (the SDK's
``save_dir``) and is in no index, but its transcript is in the SDK's app data directory, the
desktop app's by default. Transcripts without an index row are listed too.

Everything here only reads. The index is opened read-only, and as the live WAL database it
is (not ``immutable``): the app may be writing, and what it committed last is in the WAL.
One side effect is SQLite's: to read a WAL database that no process has open, it creates the
empty ``-wal`` and ``-shm`` files next to it and, being read-only, leaves them there.
"""

from contextlib import closing
from dataclasses import dataclass, replace
from datetime import UTC, datetime
import os
from pathlib import Path
import re
import sqlite3
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlparse
from urllib.request import url2pathname

import anyenv

from agentpool.log import get_logger
from agentpool_storage.antigravity_provider import transcript


if TYPE_CHECKING:
    from collections.abc import Sequence


logger = get_logger(__name__)

SUMMARIES_DB: Final = "conversation_summaries.db"
SUMMARIES_TABLE: Final = "conversation_summaries"
SUMMARY_COLUMNS: Final = (
    "conversation_id",
    "title",
    "preview",
    "step_count",
    "last_modified_time",
    "last_user_input_time",
    "workspace_uris",
    "status",
    "source",
    "project_id",
    "agent_name",
    "parent_conversation_id",
    "nesting_depth",
)
"""The columns read from the index; a version of Antigravity without one of them is fine."""

TRANSCRIPT: Final = "transcript.jsonl"
TRANSCRIPT_FULL: Final = "transcript_full.jsonl"
_LOGS: Final = os.path.join(".system_generated", "logs")  # noqa: PTH118

_SAFE_ID: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
"""Conversation ids that are safe as a directory name (Antigravity uses UUIDs)."""

_NO_TIME: Final = datetime.min.replace(tzinfo=UTC)
_FIRST_YEAR: Final = 1970
"""Times before it are unset ones (Go's zero time is in year 1)."""

_PREVIEW_LENGTH: Final = 200


def is_safe_id(conversation_id: str) -> bool:
    """Whether ``conversation_id`` can't address anything but a conversation's directory."""
    return _SAFE_ID.fullmatch(conversation_id) is not None


def _time(value: object) -> datetime | None:
    """A time of the index (``2026-12-15 06:01:15.274355270+00:00``); None if unset."""
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.year < _FIRST_YEAR:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _workspaces(value: object) -> tuple[str, ...]:
    """The folders of ``workspace_uris``: a JSON list of ``file://`` URIs (or empty)."""
    if not isinstance(value, str) or not value:
        return ()
    try:
        uris = anyenv.load_json(value, return_type=list)
    except anyenv.JsonLoadError, TypeError:
        return ()
    folders: list[str] = []
    for uri in uris:
        if not isinstance(uri, str) or not uri:
            continue
        parsed = urlparse(uri)
        if parsed.scheme == "file":
            folders.append(url2pathname(parsed.path))
        elif not parsed.scheme:
            folders.append(uri)
    return tuple(folders)


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


@dataclass(frozen=True, slots=True)
class Conversation:
    """A conversation Antigravity keeps, with the transcripts found for it."""

    conversation_id: str
    title: str | None = None
    """The title Antigravity generated; most conversations have none."""

    preview: str | None = None
    """The start of the first request."""

    step_count: int = 0
    last_modified: datetime | None = None
    last_user_input: datetime | None = None
    workspaces: tuple[str, ...] = ()
    """The workspace folders, the first being the working directory."""

    status: str = ""
    source: str = ""
    project_id: str = ""
    subagent: str = ""
    """The name of the subagent whose conversation this is (``self``: a copy of the parent)."""

    parent_id: str | None = None
    """The conversation that started this one as a subagent."""

    nesting_depth: int = 0
    transcript: Path | None = None
    """``transcript.jsonl``: long fields truncated; for scans."""

    transcript_full: Path | None = None
    """``transcript_full.jsonl``: for the messages."""

    started_by_harness: bool = False
    """Whether the transcript starts with a message of the harness and has no user input, as
    a subagent's does. Looked at only for a conversation no index lists: the index tells of
    the others whether they are a subagent's."""

    @property
    def is_subagent(self) -> bool:
        return self.parent_id is not None or self.nesting_depth > 0 or self.started_by_harness

    @property
    def cwd(self) -> str | None:
        return self.workspaces[0] if self.workspaces else None

    @property
    def display_title(self) -> str | None:
        """The title, else the first line of the first request."""
        if self.title:
            return self.title
        lines = (self.preview or "").strip().splitlines()
        return lines[0].strip() or None if lines else None

    @property
    def messages_path(self) -> Path | None:
        """The transcript to read the messages from: the full one if there is one."""
        return self.transcript_full or self.transcript

    @property
    def scan_path(self) -> Path | None:
        """The transcript to scan: the compact one if there is one."""
        return self.transcript or self.transcript_full

    def in_folder(self, cwd: str) -> bool:
        """Whether ``cwd`` is one of the workspace folders."""
        folder = Path(cwd)
        return any(Path(workspace) == folder for workspace in self.workspaces)

    def sort_time(self) -> datetime:
        return self.last_modified or _NO_TIME


class AppDataDir:
    """One Antigravity app data directory."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.summaries_db = root / SUMMARIES_DB
        self.brain = root / "brain"

    def transcripts(self, conversation_id: str) -> tuple[Path | None, Path | None]:
        """The compact and the full transcript of a conversation, where they exist."""
        # Plain strings until a file is found: a listing checks 1000s of paths
        logs = os.path.join(self.brain, conversation_id, _LOGS)  # noqa: PTH118
        compact, full = os.path.join(logs, TRANSCRIPT), os.path.join(logs, TRANSCRIPT_FULL)  # noqa: PTH118
        return (
            Path(compact) if os.path.isfile(compact) else None,  # noqa: PTH113
            Path(full) if os.path.isfile(full) else None,  # noqa: PTH113
        )

    def all_transcripts(self) -> dict[str, tuple[Path | None, Path | None]]:
        """The compact and the full transcript of every conversation that has one here."""
        try:
            names = os.listdir(self.brain)  # noqa: PTH208
        except OSError:
            return {}
        found = {name: self.transcripts(name) for name in names if is_safe_id(name)}
        return {name: paths for name, paths in found.items() if any(paths)}

    def summaries(self, conversation_id: str | None = None) -> list[dict[str, Any]]:
        """The rows of the index (or the row of one conversation), as dicts by column.

        Empty if there is no index, it can't be read or has no such table (a directory
        without one still has its transcripts).
        """
        if not self.summaries_db.is_file():
            return []
        uri = f"{self.summaries_db.resolve().as_uri()}?mode=ro"
        try:
            with closing(sqlite3.connect(uri, uri=True)) as conn:
                conn.row_factory = sqlite3.Row
                info = conn.execute(f"PRAGMA table_info({SUMMARIES_TABLE})").fetchall()
                available = {row["name"] for row in info}
                if "conversation_id" not in available:
                    return []
                columns = ", ".join(c for c in SUMMARY_COLUMNS if c in available)
                query = f"SELECT {columns} FROM {SUMMARIES_TABLE}"
                if conversation_id is None:
                    rows = conn.execute(query).fetchall()
                else:
                    query += " WHERE conversation_id = ?"
                    rows = conn.execute(query, (conversation_id,)).fetchall()
        except sqlite3.Error as e:
            logger.warning(
                "Failed to read Antigravity's index", path=str(self.summaries_db), error=str(e)
            )
            return []
        return [dict(row) for row in rows]


def _from_row(row: dict[str, Any], compact: Path | None, full: Path | None) -> Conversation | None:
    conversation_id = row.get("conversation_id")
    if not isinstance(conversation_id, str) or not is_safe_id(conversation_id):
        return None
    step_count = row.get("step_count")
    depth = row.get("nesting_depth")
    return Conversation(
        conversation_id=conversation_id,
        title=_text(row.get("title")) or None,
        preview=_text(row.get("preview")) or None,
        step_count=step_count if isinstance(step_count, int) else 0,
        last_modified=_time(row.get("last_modified_time")),
        last_user_input=_time(row.get("last_user_input_time")),
        workspaces=_workspaces(row.get("workspace_uris")),
        status=_text(row.get("status")),
        source=_text(row.get("source")),
        project_id=_text(row.get("project_id")),
        subagent=_text(row.get("agent_name")),
        parent_id=_text(row.get("parent_conversation_id")) or None,
        nesting_depth=depth if isinstance(depth, int) else 0,
        transcript=compact,
        transcript_full=full,
    )


def _unindexed(conversation_id: str, compact: Path | None, full: Path | None) -> Conversation:
    """A conversation known only by its transcript (one run through the SDK)."""
    modified: datetime | None = None
    if path := compact or full:
        try:
            modified = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
        except OSError:  # Deleted since the directory was listed
            modified = None
    return Conversation(
        conversation_id=conversation_id,
        last_modified=modified,
        transcript=compact,
        transcript_full=full,
    )


class ConversationStore:
    """The conversations of several app data directories, each listed once."""

    def __init__(self, roots: Sequence[Path]) -> None:
        self.dirs = [AppDataDir(root) for root in roots]

    def conversations(self) -> list[Conversation]:
        """Every conversation, the last modified first (blocking).

        A conversation that several indexes list is taken from the directory that has its
        transcript, else from the index that saw it last. Transcripts no index lists come
        with their first request as preview, and as a subagent's if they have none and
        start with a message of the harness (their parent is not known).
        """
        found: dict[str, Conversation] = {}
        unindexed: dict[str, Conversation] = {}
        for app_dir in self.dirs:
            transcripts = app_dir.all_transcripts()
            listed: set[str] = set()
            for row in app_dir.summaries():
                conversation_id = row.get("conversation_id")
                if not isinstance(conversation_id, str):
                    continue
                compact, full = transcripts.get(conversation_id, (None, None))
                if (conversation := _from_row(row, compact, full)) is None:
                    continue
                listed.add(conversation_id)
                known = found.get(conversation_id)
                if known is None or _better(conversation, known):
                    found[conversation_id] = conversation
            for conversation_id, paths in transcripts.items():
                if conversation_id not in listed and conversation_id not in unindexed:
                    unindexed[conversation_id] = _unindexed(conversation_id, *paths)
        orphans: set[str] = set()
        for conversation_id, conversation in unindexed.items():
            known = found.get(conversation_id)
            if known is None:
                found[conversation_id] = conversation
                orphans.add(conversation_id)
            elif known.scan_path is None:  # Listed elsewhere, its transcript is here
                found[conversation_id] = _with_transcripts(known, conversation)
        result = _with_subagents(_with_previews(list(found.values())), orphans)
        result.sort(key=Conversation.sort_time, reverse=True)
        return result

    def conversation(self, conversation_id: str) -> Conversation | None:
        """One conversation by id, without reading every index row (blocking)."""
        if not is_safe_id(conversation_id):
            return None
        best: Conversation | None = None
        transcripts: tuple[Path | None, Path | None] = (None, None)
        for app_dir in self.dirs:
            compact, full = app_dir.transcripts(conversation_id)
            if (compact or full) and not any(transcripts):
                transcripts = (compact, full)
            for row in app_dir.summaries(conversation_id):
                conversation = _from_row(row, compact, full)
                if conversation is not None and (best is None or _better(conversation, best)):
                    best = conversation
        if best is None:
            if not any(transcripts):
                return None
            orphan = _with_previews([_unindexed(conversation_id, *transcripts)])
            return _with_subagents(orphan, {conversation_id})[0]
        if best.scan_path is None and any(transcripts):
            best = _with_transcripts(best, _unindexed(conversation_id, *transcripts))
        return best


def _better(candidate: Conversation, known: Conversation) -> bool:
    """Whether ``candidate`` is the better of two index rows of one conversation."""
    has, had = candidate.scan_path is not None, known.scan_path is not None
    if has != had:
        return has
    return candidate.sort_time() > known.sort_time()


def _with_transcripts(conversation: Conversation, source: Conversation) -> Conversation:
    return replace(
        conversation, transcript=source.transcript, transcript_full=source.transcript_full
    )


def _with_previews(conversations: list[Conversation]) -> list[Conversation]:
    """Give the conversations no index describes their first request as preview."""
    bare = {
        path: i
        for i, conversation in enumerate(conversations)
        if not conversation.title
        and not conversation.preview
        and not conversation.step_count
        and (path := conversation.scan_path) is not None
    }
    if not bare:
        return conversations
    for path, request in transcript.first_requests(list(bare)).items():
        preview = request.strip()[:_PREVIEW_LENGTH] or None
        conversations[bare[path]] = replace(conversations[bare[path]], preview=preview)
    return conversations


def _with_subagents(conversations: list[Conversation], orphans: set[str]) -> list[Conversation]:
    """Mark the subagents' conversations among the ``orphans``: the ones no index lists.

    Only the ones without a preview are scanned: the others have a user's request.
    """
    candidates = {
        path: i
        for i, conversation in enumerate(conversations)
        if conversation.conversation_id in orphans
        and not conversation.preview
        and (path := conversation.scan_path) is not None
    }
    if not candidates:
        return conversations
    for path in transcript.started_by_harness(list(candidates)):
        i = candidates[path]
        conversations[i] = replace(conversations[i], started_by_harness=True)
    return conversations
