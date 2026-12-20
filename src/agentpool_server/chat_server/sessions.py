"""Which session each chat continues: ``chat/<channel>/<chat id>``, a new one after ``/new``."""

import hashlib
import json
import re
from typing import TYPE_CHECKING

import platformdirs
from upathtools import to_upath

from agentpool.log import get_logger


if TYPE_CHECKING:
    from upath import UPath

    from agentpool.messaging.chat_routes import ChatAddress


logger = get_logger(__name__)

_SAFE = re.compile(r"[A-Za-z0-9._-]+")
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
SESSION_PREFIX = "chat"


def default_state_path() -> UPath:
    """Where the chat server keeps its state by default."""
    return to_upath(platformdirs.user_data_dir("agentpool")) / "chat_sessions.json"


def safe_segment(value: str) -> str:
    """``value`` as a session ID segment: kept if it is safe, else cleaned and hashed.

    Session IDs become file and URL path parts in some storages: only ``[A-Za-z0-9._-]``
    is kept. A cleaned value gets a short hash of the original, so two chats never share
    a segment (``alice@example.com`` -> ``alice_example.com-<hash>``).
    """
    if _SAFE.fullmatch(value) and not value.startswith("."):
        return value
    digest = hashlib.sha256(value.encode()).hexdigest()[:10]
    cleaned = _UNSAFE.sub("_", value).strip("._")[:60]
    return f"{cleaned}-{digest}" if cleaned else digest


def chat_session_id(address: ChatAddress, generation: int = 0) -> str:
    """The session of a chat: its first one, or the one ``/new`` number ``generation`` began."""
    base = f"{SESSION_PREFIX}/{safe_segment(address.channel)}/{safe_segment(address.chat_id)}"
    return base if generation == 0 else f"{base}/{generation}"


class ChatSessionIds:
    """The session each chat continues, kept in a JSON file across restarts.

    Only chats that started over (``/new``) are written down: the others continue their
    first session, whose ID follows from the chat.
    """

    def __init__(self, path: UPath | None = None) -> None:
        self.path = path if path is not None else default_state_path()
        self._generations = self._load()

    def _load(self) -> dict[str, int]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except OSError, ValueError:
            logger.warning("Unreadable chat state file, starting fresh", path=str(self.path))
            return {}
        match data:
            case {"generations": dict() as generations}:
                return {str(k): v for k, v in generations.items() if isinstance(v, int)}
            case _:
                return {}

    @staticmethod
    def _key(address: ChatAddress) -> str:
        return f"{address.channel}/{address.chat_id}"

    def current(self, address: ChatAddress) -> str:
        """The session ID the chat continues."""
        return chat_session_id(address, self._generations.get(self._key(address), 0))

    def start_new(self, address: ChatAddress) -> str:
        """Start a new session for the chat: its ID."""
        key = self._key(address)
        self._generations[key] = self._generations.get(key, 0) + 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"generations": self._generations}
        self.path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return self.current(address)
