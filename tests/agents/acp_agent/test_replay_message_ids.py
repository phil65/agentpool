"""Replayed history: each turn's chunks get their own message ids (#69)."""

from aclientp.schema import AgentMessageChunk, UserMessageChunk
from pydantic_ai import ModelRequest, ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.messages import ToolReturnPart

from agentpool.agents.acp_agent.acp_converters import model_messages_to_session_updates


def test_turns_get_their_own_message_ids_and_a_turn_one_per_kind() -> None:
    messages = [
        ModelRequest(parts=[UserPromptPart("turn one")]),
        ModelResponse(parts=[TextPart("looking"), ToolCallPart("read", {}, tool_call_id="t1")]),
        ModelRequest(parts=[ToolReturnPart("read", "content", tool_call_id="t1")]),
        ModelResponse(parts=[TextPart("found it")]),
        ModelRequest(parts=[UserPromptPart("turn two")]),
        ModelResponse(parts=[TextPart("again")]),
    ]
    updates = list(model_messages_to_session_updates(messages))
    user_ids = [u.message_id for u in updates if isinstance(u, UserMessageChunk)]
    agent_ids = [u.message_id for u in updates if isinstance(u, AgentMessageChunk)]
    assert len(user_ids) == 2
    assert None not in user_ids
    assert user_ids[0] != user_ids[1]
    assert len(agent_ids) == 3
    assert agent_ids[0] == agent_ids[1]  # One turn's text, around a tool call
    assert agent_ids[1] != agent_ids[2]
