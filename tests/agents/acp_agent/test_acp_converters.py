"""Tests for ACP v2 converters and ACPMessageAccumulator."""

from typing import TYPE_CHECKING

from aclientp.schema.v2 import (
    AddDiffChange,
    AgentMessage,
    AgentMessageChunk,
    AgentThought,
    AgentThoughtChunk,
    BooleanSessionConfigOption,
    Content,
    DeleteDiffChange,
    Diff,
    DiffPatch,
    IdleStateSessionUpdate,
    McpServerHttp,
    McpServerStdio,
    ModifyDiffChange,
    MoveDiffChange,
    PlanEntry,
    PlanItems,
    PlanMarkdown,
    PlanRemoved,
    PlanUpdate,
    QuotaPool as ACPQuotaPool,
    ReplayComplete,
    SelectSessionConfigOption,
    SessionConfigSelectGroup,
    SessionConfigSelectOption,
    Terminal,
    TextContent,
    ToolCallContentChunk,
    ToolCallLocation,
    ToolCallSessionUpdate,
    UpdateSessionNotification,
    Usage,
    UserMessage,
    UserMessageChunk,
)
from pydantic import HttpUrl
from pydantic_ai import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
)
import pytest

from agentpool.agents.acp_agent.acp_converters import (
    ACPMessageAccumulator,
    ACPStreamConverter,
    acp_notifications_to_messages,
    acp_to_native_quota,
    convert_acp_content,
    mcp_config_to_acp,
    to_native_modes,
    to_run_usage,
)
from agentpool.agents.events import (
    DiffContentItem,
    LocationContentItem,
    PatchContentItem,
    PlanUpdateEvent,
    TerminalContentItem,
    TextContentItem,
    ToolCallCompleteEvent,
    ToolCallProgressEvent,
    ToolCallStartEvent,
)
from agentpool_config.mcp_server import (
    SSEMCPServerConfig,
    StdioMCPServerConfig,
    StreamableHTTPMCPServerConfig,
)


if TYPE_CHECKING:
    from aclientp.schema.v2 import SessionUpdate


def _user_chunk(text: str, message_id: str = "u1") -> UserMessageChunk:
    return UserMessageChunk(message_id=message_id, content=TextContent(text=text))


def _agent_chunk(text: str, message_id: str = "a1") -> AgentMessageChunk:
    return AgentMessageChunk(message_id=message_id, content=TextContent(text=text))


def _thought_chunk(text: str, message_id: str = "t1") -> AgentThoughtChunk:
    return AgentThoughtChunk(message_id=message_id, content=TextContent(text=text))


class TestACPMessageAccumulator:
    """Tests for ACPMessageAccumulator class (ACP v2)."""

    def test_empty_accumulator(self) -> None:
        accumulator = ACPMessageAccumulator()
        assert accumulator.finalize() == []

    def test_single_user_message(self) -> None:
        accumulator = ACPMessageAccumulator()
        accumulator.process(_user_chunk("Hello"))
        messages = accumulator.finalize()
        assert len(messages) == 1
        assert messages[0].role == "user"
        assert messages[0].content == "Hello"

    def test_multiple_user_chunks(self) -> None:
        accumulator = ACPMessageAccumulator()
        accumulator.process(_user_chunk("Hello "))
        accumulator.process(_user_chunk("world"))
        messages = accumulator.finalize()
        assert len(messages) == 1
        assert messages[0].content == "Hello world"

    def test_single_agent_message(self) -> None:
        accumulator = ACPMessageAccumulator()
        accumulator.process(_agent_chunk("Hi there"))
        messages = accumulator.finalize()
        assert len(messages) == 1
        assert messages[0].role == "assistant"
        assert messages[0].content == "Hi there"

    def test_multiple_agent_chunks(self) -> None:
        accumulator = ACPMessageAccumulator()
        accumulator.process(_agent_chunk("I am "))
        accumulator.process(_agent_chunk("Claude"))
        messages = accumulator.finalize()
        assert len(messages) == 1
        assert messages[0].content == "I am Claude"

    def test_whole_message_upserts(self) -> None:
        accumulator = ACPMessageAccumulator()
        accumulator.process(UserMessage(message_id="u1", content=[TextContent(text="Ask")]))
        accumulator.process(AgentThought(message_id="t1", content=[TextContent(text="Hmm")]))
        accumulator.process(AgentMessage(message_id="a1", content=[TextContent(text="Answer")]))
        messages = accumulator.finalize()
        assert len(messages) == 2
        assert messages[0].role == "user"
        assert messages[0].content == "Ask"
        assert messages[1].role == "assistant"
        assert messages[1].content == "Answer"
        response = messages[1].messages[0]
        assert isinstance(response, ModelResponse)
        assert any(isinstance(p, ThinkingPart) and p.content == "Hmm" for p in response.parts)

    def test_whole_message_replaces_only_its_own_text(self) -> None:
        accumulator = ACPMessageAccumulator()
        accumulator.process(_agent_chunk("Draft", "a1"))
        accumulator.process(AgentMessage(message_id="a1", content=[TextContent(text="First. ")]))
        accumulator.process(AgentMessage(message_id="a2", content=[TextContent(text="Sec")]))
        accumulator.process(_agent_chunk("ond.", "a2"))
        [message] = accumulator.finalize()
        assert message.content == "First. Second."

    def test_user_then_agent_message(self) -> None:
        accumulator = ACPMessageAccumulator()
        accumulator.process(_user_chunk("Hello"))
        accumulator.process(_agent_chunk("Hi!"))
        messages = accumulator.finalize()
        assert len(messages) == 2
        assert messages[0].role == "user"
        assert messages[0].content == "Hello"
        assert messages[1].role == "assistant"
        assert messages[1].content == "Hi!"

    def test_parent_id_linking(self) -> None:
        accumulator = ACPMessageAccumulator()
        accumulator.process(_user_chunk("Hello"))
        accumulator.process(_agent_chunk("Hi!"))
        messages = accumulator.finalize()
        assert messages[0].parent_id is None
        assert messages[1].parent_id == messages[0].message_id

    def test_agent_thought_chunks(self) -> None:
        accumulator = ACPMessageAccumulator()
        accumulator.process(_thought_chunk("thinking..."))
        accumulator.process(_agent_chunk("Result"))
        messages = accumulator.finalize()
        assert len(messages) == 1
        msg = messages[0]
        assert msg.role == "assistant"
        assert len(msg.messages) == 1
        response = msg.messages[0]
        assert isinstance(response, ModelResponse)
        thinking_parts = [p for p in response.parts if isinstance(p, ThinkingPart)]
        assert len(thinking_parts) == 1
        assert thinking_parts[0].content == "thinking..."

    def test_tool_call_complete_upsert(self) -> None:
        accumulator = ACPMessageAccumulator()
        accumulator.process(
            ToolCallSessionUpdate(
                tool_call_id="tc-123",
                name="read_file",
                title="Reading test.txt",
                raw_input={"path": "/tmp/test.txt"},
            )
        )
        accumulator.process(
            ToolCallSessionUpdate(
                tool_call_id="tc-123",
                status="completed",
                raw_output="file contents here",
            )
        )
        accumulator.process(_agent_chunk("Done"))
        messages = accumulator.finalize()
        assert len(messages) == 1
        msg = messages[0]
        assert msg.role == "assistant"
        assert len(msg.messages) == 3
        assert isinstance(msg.messages[0], ModelResponse)
        tool_call_parts = [p for p in msg.messages[0].parts if isinstance(p, ToolCallPart)]
        assert len(tool_call_parts) == 1
        assert tool_call_parts[0].tool_name == "read_file"
        assert tool_call_parts[0].tool_call_id == "tc-123"
        assert isinstance(msg.messages[1], ModelRequest)
        tool_return_parts = [p for p in msg.messages[1].parts if isinstance(p, ToolReturnPart)]
        assert len(tool_return_parts) == 1
        assert tool_return_parts[0].content == "file contents here"
        assert isinstance(msg.messages[2], ModelResponse)
        text_parts = [p for p in msg.messages[2].parts if isinstance(p, TextPart)]
        assert len(text_parts) == 1
        assert text_parts[0].content == "Done"

    def test_pending_tool_call(self) -> None:
        accumulator = ACPMessageAccumulator()
        accumulator.process(
            ToolCallSessionUpdate(
                tool_call_id="tc-456",
                title="slow_tool",
                raw_input={"arg": "value"},
            )
        )
        messages = accumulator.finalize()
        assert len(messages) == 1
        response = messages[0].messages[0]
        assert isinstance(response, ModelResponse)
        tool_call_parts = [p for p in response.parts if isinstance(p, ToolCallPart)]
        assert len(tool_call_parts) == 1
        assert tool_call_parts[0].tool_name == "slow_tool"

    def test_metadata_fields(self) -> None:
        accumulator = ACPMessageAccumulator(
            session_id="conv-123",
            agent_name="test-agent",
            model_name="test-model",
        )
        accumulator.process(_agent_chunk("Hi"))
        messages = accumulator.finalize()
        assert messages[0].session_id == "conv-123"
        assert messages[0].name == "test-agent"
        assert messages[0].model_name == "test-model"

    def test_reset(self) -> None:
        accumulator = ACPMessageAccumulator()
        accumulator.process(_agent_chunk("Hi"))
        accumulator.reset()
        assert accumulator.finalize() == []

    def test_process_notification(self) -> None:
        accumulator = ACPMessageAccumulator()
        notification = UpdateSessionNotification(session_id="sess-1", update=_agent_chunk("Hello"))
        accumulator.process(notification.update)
        messages = accumulator.finalize()
        assert len(messages) == 1
        assert messages[0].content == "Hello"

    def test_lifecycle_updates_do_not_create_empty_messages(self) -> None:
        accumulator = ACPMessageAccumulator()
        accumulator.process(ReplayComplete())
        accumulator.process(IdleStateSessionUpdate(stop_reason="end_turn"))
        assert accumulator.finalize() == []


class TestACPNotificationsToMessages:
    """Tests for acp_notifications_to_messages convenience function."""

    def test_basic_conversion(self) -> None:
        updates: list[SessionUpdate] = [_user_chunk("Hi"), _agent_chunk("Hello")]
        messages = acp_notifications_to_messages(updates)
        assert len(messages) == 2
        assert messages[0].role == "user"
        assert messages[1].role == "assistant"

    def test_with_metadata(self) -> None:
        messages = acp_notifications_to_messages(
            [_agent_chunk("Hi")],
            session_id="conv-1",
            agent_name="agent-1",
            model_name="model-1",
        )
        assert messages[0].session_id == "conv-1"
        assert messages[0].name == "agent-1"
        assert messages[0].model_name == "model-1"

    def test_empty_input(self) -> None:
        assert acp_notifications_to_messages([]) == []


def test_tool_call_update_patch_semantics_and_content_chunks() -> None:
    """tool_call_update upserts apply patch semantics (omitted=keep, null=clear)."""
    converter = ACPStreamConverter(session_id="s1")

    # 1. First upsert creates ToolCallStartEvent
    start_events = converter.convert(
        ToolCallSessionUpdate(
            tool_call_id="tc-1",
            name="read_file",
            title="Reading foo.py",
            kind="read",
            raw_input={"path": "/a/foo.py"},
            locations=[ToolCallLocation(path="/a/foo.py", line=10)],
        )
    )
    assert start_events == [
        ToolCallStartEvent(
            tool_call_id="tc-1",
            tool_name="read_file",
            title="Reading foo.py",
            kind="read",
            locations=[LocationContentItem(path="/a/foo.py", line=10)],
            raw_input={"path": "/a/foo.py"},
        )
    ]

    # 2. Content chunk appends without replacing
    chunk_events = converter.convert(
        ToolCallContentChunk(
            tool_call_id="tc-1",
            content=Content(content=TextContent(text="line 1\n")),
        )
    )
    assert chunk_events == [
        ToolCallProgressEvent(
            tool_call_id="tc-1",
            status="pending",
            items=[TextContentItem(text="line 1\n")],
            replace_content=False,
        )
    ]

    # 3. Patch with content=None clears content, omitted fields stay intact
    clear_events = converter.convert(
        ToolCallSessionUpdate(
            tool_call_id="tc-1",
            status="in_progress",
            content=None,
        )
    )
    assert clear_events == [
        ToolCallProgressEvent(
            tool_call_id="tc-1",
            status="in_progress",
            items=[],
            replace_content=True,
        )
    ]

    # 4. Terminal patch remembers name and raw_input from earlier patch
    done_events = converter.convert(
        ToolCallSessionUpdate(
            tool_call_id="tc-1",
            status="completed",
            raw_output="done",
        )
    )
    assert done_events == [
        ToolCallCompleteEvent(
            tool_call_id="tc-1",
            tool_name="read_file",
            tool_input={"path": "/a/foo.py"},
            tool_result="done",
            agent_name="",
            message_id="",
        )
    ]

    # 5. Duplicate terminal update is ignored
    assert converter.convert(ToolCallSessionUpdate(tool_call_id="tc-1", status="completed")) == []


def test_tool_call_upsert_immediately_terminal_emits_start_and_complete() -> None:
    converter = ACPStreamConverter(session_id="s1")
    events = converter.convert(
        ToolCallSessionUpdate(
            tool_call_id="tc-fast",
            name="bash",
            title="echo hi",
            status="failed",
            raw_input={"cmd": "echo hi"},
            raw_output="boom",
        )
    )
    assert [type(e) for e in events] == [ToolCallStartEvent, ToolCallCompleteEvent]
    complete = events[1]
    assert isinstance(complete, ToolCallCompleteEvent)
    assert complete.tool_name == "bash"
    assert complete.tool_input == {"cmd": "echo hi"}
    assert complete.error == "boom"


def test_plan_update_and_plan_removed() -> None:
    converter = ACPStreamConverter(session_id="s1")
    items_events = converter.convert(
        PlanUpdate(
            plan=PlanItems(
                plan_id="p1",
                entries=[PlanEntry(content="Step 1", priority="high", status="in_progress")],
            )
        )
    )
    assert len(items_events) == 1
    assert isinstance(items_events[0], PlanUpdateEvent)
    assert items_events[0].entries[0].content == "Step 1"

    md_events = converter.convert(
        PlanUpdate(plan=PlanMarkdown(plan_id="p1", content="# Plan\n- Do X"))
    )
    assert isinstance(md_events[0], PlanUpdateEvent)
    assert md_events[0].entries[0].content == "# Plan\n- Do X"

    removed_events = converter.convert(PlanRemoved(plan_id="p1"))
    assert removed_events == [PlanUpdateEvent(entries=[])]


def test_convert_acp_content_v2_items() -> None:
    items = convert_acp_content([
        Terminal(terminal_id="term-1"),
        Content(content=TextContent(text="hello")),
        Diff(changes=[AddDiffChange(path="/a.py"), ModifyDiffChange(path="/b.py")]),
    ])
    assert items == [
        TerminalContentItem(terminal_id="term-1"),
        TextContentItem(text="hello"),
        DiffContentItem(path="/a.py", old_text=None, new_text=""),
        PatchContentItem(path="/b.py", patch=""),
    ]


def _diff(text: str, change: AddDiffChange | ModifyDiffChange) -> Diff:
    return Diff(changes=[change], patch=DiffPatch(format="git_patch", text=text))


EDIT = """\
diff --git a/w/a.py b/w/a.py
--- a/w/a.py
+++ b/w/a.py
@@ -1,2 +1,2 @@
 x = 1
-y = 2
+y = 3
"""


def test_the_patch_of_an_edited_file_is_not_its_content() -> None:
    items = convert_acp_content([_diff(EDIT, ModifyDiffChange(path="/w/a.py"))])
    assert items == [PatchContentItem(path="/w/a.py", patch=EDIT)]


def test_an_added_file_has_the_content_its_patch_adds() -> None:
    header = "diff --git a/w/a.md b/w/a.md\nnew file mode 100644\n--- /dev/null\n+++ b/w/a.md\n"
    patch = f"{header}@@ -0,0 +1,3 @@\n+a\f1\n+\n+++b\n\\ No newline at end of file\n"
    items = convert_acp_content([_diff(patch, AddDiffChange(path="/w/a.md"))])
    assert items == [DiffContentItem(path="/w/a.md", old_text=None, new_text="a\f1\n\n++b")]


def test_a_patch_of_several_files_is_split() -> None:
    """The names in the patch are relative to the repository or absolute, in any order."""
    added = "diff --git a/new.py b/new.py\nnew file mode 100644\n@@ -0,0 +1 @@\n+new\n"
    deleted = "diff --git a/lib/a.py b/lib/a.py\ndeleted file mode 100644\n@@ -1 +0,0 @@\n-old\n"
    edited = "diff --git /w/a.py /w/a.py\n@@ -1 +1 @@\n-1\n+2\n"
    moved = "diff --git a/b.py b/c.py\nrename from b.py\nrename to c.py\n"
    items = convert_acp_content([
        Diff(
            changes=[
                DeleteDiffChange(path="/w/lib/a.py"),
                ModifyDiffChange(path="/w/a.py"),
                MoveDiffChange(old_path="/w/b.py", path="/w/c.py"),
                AddDiffChange(path="/w/new.py"),
                ModifyDiffChange(path="/w/not-in-the-patch.bin"),
            ],
            patch=DiffPatch(format="git_patch", text=edited + added + moved + deleted),
        )
    ])
    assert items == [
        PatchContentItem(path="/w/lib/a.py", patch=deleted, status="deleted"),
        PatchContentItem(path="/w/a.py", patch=edited),
        PatchContentItem(path="/w/c.py", patch=moved),
        DiffContentItem(path="/w/new.py", new_text="new\n"),
        PatchContentItem(path="/w/not-in-the-patch.bin", patch=""),
    ]


def test_to_native_modes_v2_config_options() -> None:
    options = [
        SelectSessionConfigOption(
            config_id="__v1_mode__",
            name="Mode",
            category="mode",
            current_value="ask",
            options=[
                SessionConfigSelectOption(value="ask", name="Ask"),
                SessionConfigSelectOption(value="code", name="Code", description="Edit files"),
            ],
        ),
        SelectSessionConfigOption(
            config_id="model",
            name="Model",
            category="model",
            current_value="m1",
            options=[
                SessionConfigSelectGroup(
                    group_id="g1",
                    name="Fast",
                    options=[SessionConfigSelectOption(value="m1", name="Model 1")],
                )
            ],
        ),
        BooleanSessionConfigOption(
            config_id="fast",
            name="Fast mode",
            category="speed",
            current_value=True,
        ),
    ]
    categories = to_native_modes(options)
    assert [c.id for c in categories] == ["__v1_mode__", "model", "fast"]
    assert categories[0].category == "mode"
    assert categories[0].current_mode_id == "ask"
    assert categories[1].available_modes[0].value == "m1"
    assert categories[2].current_mode_id == "true"
    assert categories[2].category == "speed"


def test_mcp_config_to_acp_v2() -> None:
    stdio = mcp_config_to_acp(StdioMCPServerConfig(name="s", command="/bin/srv", args=["--x"]))
    assert isinstance(stdio, McpServerStdio)
    assert stdio.command == "/bin/srv"

    http = mcp_config_to_acp(
        StreamableHTTPMCPServerConfig(
            name="h",
            url=HttpUrl("http://localhost:8080/mcp"),
            headers={"Authorization": "Bearer t"},
        )
    )
    assert isinstance(http, McpServerHttp)
    assert http.url == "http://localhost:8080/mcp"

    assert mcp_config_to_acp(SSEMCPServerConfig(name="sse", url=HttpUrl("http://x/sse"))) is None


def test_to_run_usage() -> None:
    usage = to_run_usage(
        Usage(
            total_tokens=150,
            input_tokens=100,
            output_tokens=50,
            thought_tokens=20,
            cached_read_tokens=30,
            cached_write_tokens=10,
        )
    )
    assert usage.input_tokens == 100
    assert usage.output_tokens == 50
    assert usage.output_reasoning_tokens == 20
    assert usage.cache_read_tokens == 30
    assert usage.cache_write_tokens == 10


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ({}, (150, 0)),  # Only the total is required: unattributed tokens count as input
        ({"input_tokens": 100}, (100, 50)),
        ({"output_tokens": 50}, (100, 50)),
        ({"input_tokens": None, "output_tokens": None}, (150, 0)),
    ],
)
def test_to_run_usage_keeps_the_total_when_counts_are_missing(
    counts: dict[str, int | None], expected: tuple[int, int]
) -> None:
    usage = to_run_usage(Usage(total_tokens=150, **counts))
    assert (usage.input_tokens, usage.output_tokens) == expected
    assert usage.total_tokens == 150


def test_quota_keeps_only_web_links_as_usage_pages() -> None:
    """A link from the agent gets opened in a browser: nothing but ``http(s)``."""
    pools = [
        ACPQuotaPool(pool_id="none", meters=[]),
        ACPQuotaPool(pool_id="null", url=None, meters=[]),
        ACPQuotaPool(pool_id="script", url="javascript:alert(1)", meters=[]),
        ACPQuotaPool(pool_id="file", url="file:///etc/passwd", meters=[]),
        ACPQuotaPool(pool_id="bare", url="example.com/usage", meters=[]),
        ACPQuotaPool(pool_id="web", url="https://example.com/usage", meters=[]),
        ACPQuotaPool(pool_id="other", url="http://example.com/other", meters=[]),
    ]
    status = acp_to_native_quota(pools)
    assert [p.url for p in status.pools] == [
        None,
        None,
        None,
        None,
        None,
        "https://example.com/usage",
        "http://example.com/other",
    ]
    assert status.usage_url == "https://example.com/usage"  # The first one named
    assert acp_to_native_quota(pools[:5]).usage_url is None


if __name__ == "__main__":
    pytest.main([__file__, "-vv"])
