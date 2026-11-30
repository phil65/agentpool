"""pi_sdk against a fake `pi --mode rpc` speaking the pi 1.7 wire format."""

import sys
import textwrap

import pytest

from pi_sdk.client import RpcClient, RpcClientOptions
from pi_sdk.models import (
    AgentEndEvent,
    AgentSessionEventAdapter,
    AgentSettledEvent,
    LabelEntry,
    MessageUpdateEvent,
    SessionMessageEntry,
)


pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="shebang script")

USAGE = {
    "input": 100,
    "output": 1,
    "cacheRead": 0,
    "cacheWrite": 0,
    "totalTokens": 101,
    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0},
}
ASSISTANT = {
    "role": "assistant",
    "content": [{"type": "text", "text": "Hello"}],
    "api": "anthropic-messages",
    "provider": "anthropic",
    "model": "m",
    "usage": USAGE,
    "stopReason": "stop",
    "timestamp": 1,
    "durationMs": 12,
}

# Records a real pi 1.7 emits for one prompt: an overloaded first run that is
# retried (agent_end.willRetry), then the successful run and agent_settled.
RUN = [
    {"type": "agent_start"},
    {"type": "agent_end", "messages": [], "willRetry": True},
    {
        "type": "auto_retry_start",
        "attempt": 1,
        "maxAttempts": 3,
        "delayMs": 1,
        "errorMessage": "529 overloaded",
    },
    {"type": "agent_start"},
    {"type": "turn_start"},
    {
        "type": "message_update",
        "usage": USAGE,
        "assistantMessageEvent": {"type": "text_delta", "contentIndex": 0, "delta": "Hello"},
    },
    {
        "type": "message_update",
        "usage": USAGE,
        "assistantMessageEvent": {
            "type": "toolcall_start",
            "contentIndex": 1,
            "id": "call_1",
            "toolName": "bash",
        },
    },
    {"type": "message_end", "message": ASSISTANT},
    {"type": "turn_end", "message": ASSISTANT, "toolResults": []},
    {"type": "agent_end", "messages": [ASSISTANT], "willRetry": False},
    {"type": "auto_retry_end", "success": True, "attempt": 2},
    {"type": "agent_settled", "aborted": False},
]
ENTRIES = [
    {
        "type": "message",
        "id": "e1",
        "parentId": None,
        "timestamp": "2026-11-30T00:00:00Z",
        "message": {"role": "system", "content": "be brief", "timestamp": 1},
    },
    {
        "type": "label",
        "id": "e2",
        "parentId": "e1",
        "timestamp": "2026-11-30T00:00:01Z",
        "targetId": "e1",
        "label": "start",
    },
]

FAKE_PI = """
import json, sys

RUN = json.loads(sys.argv[-1])
ENTRIES = json.loads(sys.argv[-2])

def out(obj):
    sys.stdout.write(json.dumps(obj) + "\\n")
    sys.stdout.flush()

for line in sys.stdin:
    cmd = json.loads(line)
    reply = {"id": cmd.get("id"), "type": "response", "command": cmd["type"], "success": True}
    match cmd["type"]:
        case "prompt" if cmd["message"].startswith("/"):
            out({**reply, "data": {"disposition": "handled"}})
        case "prompt":
            out({**reply, "data": {"disposition": "started"}})
            for event in RUN:
                out(event)
        case "steer" | "follow_up":
            out({**reply, "data": {"disposition": "queued"}})
        case "clear_queue":
            out({**reply, "data": {"steering": ["a"], "followUp": []}})
        case "get_available_thinking_levels":
            out({**reply, "data": {"levels": ["off", "high", "max"]}})
        case "get_entries":
            entries = ENTRIES[1:] if cmd.get("since") == "e1" else ENTRIES
            out({**reply, "data": {"entries": entries, "leafId": "e2"}})
        case "get_tree":
            node = {"entry": ENTRIES[1], "children": [], "label": "start"}
            out({**reply, "data": {"tree": [{"entry": ENTRIES[0], "children": [node]}],
                                   "leafId": "e2"}})
        case "clone":
            out({**reply, "data": {"cancelled": False}})
        case "bash":
            out({"type": "bash_execution_update", "id": cmd["id"], "delta": "hi\\n"})
            assert cmd.get("excludeFromContext") is True
            out({**reply, "data": {"output": "hi\\n", "exitCode": 0, "cancelled": False,
                                   "truncated": False}})
        case _:
            out({**reply, "success": False, "error": "unknown " + cmd["type"]})
"""


@pytest.fixture
async def client(tmp_path):
    import json

    script = tmp_path / "pi"
    script.write_text(f"#!{sys.executable}\n" + textwrap.dedent(FAKE_PI))
    script.chmod(0o755)
    args = [json.dumps(ENTRIES), json.dumps(RUN)]
    async with RpcClient(RpcClientOptions(cli_path=str(script), args=args)) as c:
        yield c


async def test_prompt_and_wait_waits_for_agent_settled(client: RpcClient):
    events = await client.prompt_and_wait("hi", timeout=5)

    assert [e.type for e in events] == [e["type"] for e in RUN]  # nothing dropped
    assert isinstance(events[1], AgentEndEvent)
    assert events[1].will_retry
    assert isinstance(events[-1], AgentSettledEvent)
    update = events[5]
    assert isinstance(update, MessageUpdateEvent)
    assert update.usage.total_tokens == 101


async def test_prompt_and_wait_returns_when_prompt_is_handled(client: RpcClient):
    assert await client.prompt_and_wait("/compact", timeout=5) == []


async def test_dispositions(client: RpcClient):
    assert await client.prompt("/name x") == "handled"
    assert await client.steer("s") == "queued"
    assert await client.follow_up("f") == "queued"


async def test_new_commands(client: RpcClient):
    queue = await client.clear_queue()
    assert (queue.steering, queue.follow_up) == (["a"], [])
    assert await client.get_available_thinking_levels() == ["off", "high", "max"]
    assert await client.clone() is False

    entries = await client.get_entries()
    assert isinstance(entries.entries[0], SessionMessageEntry)
    assert entries.entries[0].message.role == "system"
    assert entries.leaf_id == "e2"
    later = await client.get_entries(since="e1")
    assert [e.id for e in later.entries] == ["e2"]

    tree = await client.get_tree()
    child = tree.tree[0].children[0]
    assert isinstance(child.entry, LabelEntry)
    assert child.label == "start"


async def test_bash_streams_updates_and_excludes_from_context(client: RpcClient):
    seen = []
    client.on_event(seen.append)
    result = await client.bash("echo hi", exclude_from_context=True)
    assert result.exit_code == 0
    assert [(e.type, e.delta) for e in seen] == [("bash_execution_update", "hi\n")]


@pytest.mark.parametrize(
    "record",
    [
        {"type": "entry_appended", "entry": ENTRIES[1]},
        {"type": "session_info_changed"},
        {"type": "thinking_level_changed", "level": "max"},
        {
            "type": "summarization_retry_scheduled",
            "attempt": 1,
            "maxAttempts": 3,
            "delayMs": 2000,
            "errorMessage": "terminated",
        },
        {"type": "summarization_retry_attempt_start", "source": "branchSummary"},
        {"type": "summarization_retry_finished"},
        {"type": "extension_error", "extensionPath": "/x.ts", "event": "tool_call", "error": "e"},
        {
            "type": "tool_execution_end",
            "toolCallId": "c",
            "parentToolCallId": "p",
            "toolName": "bash",
            "result": {},
            "isError": False,
            "durationMs": 3,
        },
    ],
)
def test_session_events_validate(record):
    assert AgentSessionEventAdapter.validate_python(record).type == record["type"]
