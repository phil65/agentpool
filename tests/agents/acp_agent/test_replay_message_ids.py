"""Replayed history: message ids (#69), whole messages before chunks (#106)."""

from aclientp.schema import v2
from pydantic_ai import ModelRequest, ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.messages import ToolReturnPart

from agentpool.messaging import ChatMessage
from agentpool_server.acp_server.replay import history_to_session_updates, whole_first


def test_turns_get_their_own_message_ids_and_a_turn_one_per_kind() -> None:
    first = ChatMessage.user_prompt("turn one", message_id="user-1")
    answer = ChatMessage(
        content="found it",
        role="assistant",
        message_id="answer-1",
        messages=[
            ModelResponse(parts=[TextPart("looking"), ToolCallPart("read", {}, tool_call_id="t1")]),
            ModelRequest(parts=[ToolReturnPart("read", "content", tool_call_id="t1")]),
            ModelResponse(parts=[TextPart("found it")]),
        ],
    )
    # A turn stored as one message has no ID of its prompt
    whole_turn = ChatMessage(
        content="again",
        role="assistant",
        message_id="answer-2",
        messages=[
            ModelRequest(parts=[UserPromptPart("turn two")]),
            ModelResponse(parts=[TextPart("again")]),
        ],
    )
    updates = list(history_to_session_updates([first, answer, whole_turn]))
    user_ids = [u.message_id for u in updates if isinstance(u, v2.UserMessage)]
    agent_ids = [u.message_id for u in updates if isinstance(u, v2.AgentMessageChunk)]
    assert user_ids[0] == "user-1"  # The ID its session/prompt was answered with
    assert len(set(user_ids)) == len(user_ids) == 2
    assert "answer-2" not in user_ids
    assert len(agent_ids) == 3
    assert agent_ids[0] == agent_ids[1]  # One turn's text, around a tool call
    assert agent_ids[1] != agent_ids[2]


def test_whole_entities_come_before_their_chunks() -> None:
    def text(value: str) -> v2.TextContent:
        return v2.TextContent(text=value)

    item = v2.Content(content=text("out"))
    updates: list[tuple[str, v2.SessionUpdate]] = [
        ("s", v2.AgentMessageChunk(message_id="m", content=text("a"))),
        ("s", v2.AgentMessageChunk(message_id="m", content=text("b"))),
        ("child", v2.AgentMessageChunk(message_id="m", content=text("c"))),
        ("s", v2.AgentThoughtChunk(message_id="m", content=text("d"))),
        ("s", v2.ToolCallSessionUpdate(tool_call_id="t", title="Run")),
        ("s", v2.ToolCallContentChunk(tool_call_id="t", content=item)),
        ("s", v2.TerminalUpdate(terminal_id="x", output=v2.TerminalOutput.from_bytes(b"1"))),
        ("s", v2.TerminalOutputChunk.from_bytes("x", b"2")),
    ]
    notifications = [
        v2.UpdateSessionNotification(session_id=session_id, update=update)
        for session_id, update in updates
    ]
    replayed = [n.update for n in whole_first(notifications)]
    assert replayed == [
        v2.AgentMessage(message_id="m", content=[text("a")]),
        updates[1][1],
        v2.AgentMessage(message_id="m", content=[text("c")]),
        v2.AgentThought(message_id="m", content=[text("d")]),
        updates[4][1],
        v2.ToolCallSessionUpdate(tool_call_id="t", content=[item]),
        updates[6][1],
        updates[7][1],
    ]
