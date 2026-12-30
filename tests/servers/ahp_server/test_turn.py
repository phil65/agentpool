"""An agent's events as actions of a chat, live and from a stored conversation."""

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
import pytest

from agentpool.agents.events import (
    DiffContentItem,
    RunErrorEvent,
    TextContentItem,
    ToolCallCompleteEvent,
    ToolCallProgressEvent,
    ToolCallStartEvent,
)
from agentpool.messaging import ChatMessage
from agentpool_server.ahp_server.content import ContentStore
from agentpool_server.ahp_server.history import restore_turns
from agentpool_server.ahp_server.models import (
    ChatState,
    ChatTurnStartedAction,
    Message,
    MessageOrigin,
)
from agentpool_server.ahp_server.reducers import reduce_chat
from agentpool_server.ahp_server.turn import PROGRESS_INTERVAL, TurnConverter
from agentpool_server.ahp_server.wire import dump, timestamp


if TYPE_CHECKING:
    from pydantic import BaseModel


USER = MessageOrigin(kind="user")


class Chat:
    """A chat with a running turn, and the converter that fills it."""

    def __init__(self) -> None:
        self.now = 1_000_000
        self.contents = ContentStore()
        self.state = ChatState(resource="", title="", status=1, modified_at=timestamp(), turns=[])
        self.actions: list[BaseModel] = []
        message = Message(text="Go", origin=USER)
        self.emit(ChatTurnStartedAction(turn_id="t1", started_at=timestamp(), message=message))
        self.converter = TurnConverter("t1", self.emit, self.contents, clock=lambda: self.now)

    def emit(self, action: BaseModel) -> None:
        self.actions.append(action)
        self.state = reduce_chat(self.state, action)

    def handle(self, *events: Any) -> None:
        for event in events:
            self.now += 10
            self.converter.handle(event)

    @property
    def parts(self) -> list[dict[str, Any]]:
        """The parts of the last turn."""
        turns = [*self.state.turns, *([self.state.active_turn] if self.state.active_turn else [])]
        return [dump(part) for part in turns[-1].response_parts]


def started(call_id: str = "c1", name: str = "edit", **fields: Any) -> ToolCallStartEvent:
    return ToolCallStartEvent(tool_call_id=call_id, tool_name=name, title=name, **fields)


def completed(call_id: str = "c1", result: Any = "ok", **fields: Any) -> ToolCallCompleteEvent:
    return ToolCallCompleteEvent(
        tool_name="edit",
        tool_call_id=call_id,
        tool_input={},
        tool_result=result,
        agent_name="a",
        message_id="m",
        **fields,
    )


def test_reasoning_has_a_duration() -> None:
    chat = Chat()
    chat.handle(
        PartStartEvent(index=0, part=ThinkingPart("Hm")),
        PartDeltaEvent(index=0, delta=ThinkingPartDelta(content_delta="m.")),
        PartStartEvent(index=1, part=TextPart("Yes")),
        PartDeltaEvent(index=1, delta=TextPartDelta("!")),
    )
    chat.converter.complete()
    reasoning, answer = chat.parts
    assert (reasoning["kind"], reasoning["content"]) == ("reasoning", "Hmm.")
    assert reasoning["duration"] == 20
    assert (answer["kind"], answer["content"]) == ("markdown", "Yes!")
    assert chat.state.turns[0].state == "complete"


def test_an_edit_links_the_file_before_and_after() -> None:
    chat = Chat()
    diff = DiffContentItem(path="/work/a.py", old_text="a\nb\n", new_text="a\nc\nd\n")
    chat.handle(started(), ToolCallProgressEvent(tool_call_id="c1", items=[diff]), completed())
    ((edit, text),) = [part["toolCall"]["content"] for part in chat.parts]
    assert (edit["before"]["uri"], edit["diff"]) == (
        "file:///work/a.py",
        {"added": 2, "removed": 1},
    )
    after = chat.contents.get(edit["after"]["content"]["uri"])
    assert after == b"a\nc\nd\n"
    assert chat.contents.get(edit["before"]["content"]["uri"]) == b"a\nb\n"
    assert text["text"] == "ok"


def test_files_of_the_same_name_are_kept_apart() -> None:
    chat = Chat()
    diffs = [
        DiffContentItem(path=path, old_text="", new_text=path) for path in ("/a/x.py", "/b/x.py")
    ]
    chat.handle(started(), ToolCallProgressEvent(tool_call_id="c1", items=diffs), completed())
    edits = chat.parts[0]["toolCall"]["content"][:2]
    contents = [chat.contents.get(edit["after"]["content"]["uri"]) for edit in edits]
    assert contents == [b"/a/x.py", b"/b/x.py"]


async def test_the_last_output_of_a_burst_is_shown() -> None:
    chat = Chat()
    chat.handle(started())
    for line in ("one\n", "two\n", "three\n"):
        item = TextContentItem(text=line)
        chat.handle(ToolCallProgressEvent(tool_call_id="c1", items=[item]))
    assert chat.parts[0]["toolCall"]["content"][0]["text"] == "one\n"
    await asyncio.sleep(PROGRESS_INTERVAL * 2)
    assert chat.parts[0]["toolCall"]["content"][0]["text"] == "one\ntwo\nthree\n"
    assert len(chat.actions) == 5  # Two updates, not three


@pytest.mark.parametrize(
    "event", [completed(error="No such file"), completed(result={"error": "No such file"})]
)
def test_a_failed_tool_call(event: ToolCallCompleteEvent) -> None:
    chat = Chat()
    chat.handle(started(), event)
    call = chat.parts[0]["toolCall"]
    assert (call["success"], call["error"]["message"]) == (False, "No such file")


def test_a_steering_message_waits_for_running_tools() -> None:
    chat = Chat()
    chat.handle(started("c1"), started("c2"))
    chat.converter.steered("s1", Message(text="Wait", origin=USER))
    chat.handle(completed("c1"))
    assert not chat.state.turns
    chat.handle(completed("c2"))
    assert [t.id for t in chat.state.turns] == ["t1"]
    assert chat.state.active_turn is not None
    assert chat.state.active_turn.message.text == "Wait"
    chat.handle(PartStartEvent(index=0, part=TextPart("Sure")))
    assert chat.parts[0]["content"] == "Sure"


def test_a_steering_message_isn_t_lost_if_a_tool_never_ends() -> None:
    chat = Chat()
    chat.handle(started())
    chat.converter.steered("s1", Message(text="Wait", origin=USER))
    chat.converter.complete()
    assert [t.message.text for t in chat.state.turns] == ["Go", "Wait"]


def test_errors_of_the_run_end_the_turn() -> None:
    chat = Chat()
    chat.handle(RunErrorEvent(message="Out of tokens", agent_name="a"))
    chat.converter.complete()
    assert chat.state.turns[0].state == "error"
    assert "Out of tokens" in str(chat.parts)


def test_nothing_is_shown_after_the_end() -> None:
    chat = Chat()
    chat.converter.detach()
    before = len(chat.actions)
    chat.handle(PartStartEvent(index=0, part=TextPart("Late")), completed())
    chat.converter.complete()
    assert len(chat.actions) == before


# --- history -------------------------------------------------------------------------------


def test_stored_messages_become_turns() -> None:
    exchange = [
        ModelRequest(parts=[UserPromptPart("Read it")]),
        ModelResponse(
            parts=[ThinkingPart("Hm"), ToolCallPart("read", {"path": "a"}, tool_call_id="c1")]
        ),
        ModelRequest(parts=[ToolReturnPart("read", "content", tool_call_id="c1")]),
        ModelResponse(parts=[TextPart("Done")]),
    ]
    question = ChatMessage(content="Read it", role="user", message_id="u1")
    answer = ChatMessage(
        content="Done", role="assistant", message_id="a1", parent_id="u1", messages=exchange
    )
    unanswered = ChatMessage(content="Hello?", role="user", message_id="u2")
    turns = restore_turns([question, answer, unanswered], ContentStore(), None)
    assert [(t.id, t.message.text, t.state) for t in turns] == [
        ("u1", "Read it", "complete"),
        ("u2", "Hello?", "cancelled"),
    ]
    reasoning, call, text = [dump(part) for part in turns[0].response_parts]
    assert (reasoning["content"], text["content"]) == ("Hm", "Done")
    assert call["toolCall"]["content"][0]["text"] == "content"


def test_an_answer_stored_alone_has_its_prompt() -> None:
    exchange = [
        ModelRequest(parts=[UserPromptPart("Hi")]),
        ModelResponse(parts=[TextPart("Hello")]),
    ]
    answer = ChatMessage(content="Hello", role="assistant", message_id="a1", messages=exchange)
    (turn,) = restore_turns([answer], ContentStore(), None)
    assert (turn.message.text, turn.state) == ("Hi", "complete")


def test_old_content_makes_room() -> None:
    store = ContentStore(max_size=10)
    first, second = store.add("1", "/a.txt", "12345678"), store.add("2", "/a.txt", "12345678")
    assert Path(second).name == "a.txt"
    assert store.get(first) is None
    assert store.get(second) == b"12345678"
