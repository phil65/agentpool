"""History replay shows what the user wrote: not injected context, not tool content."""

from aclientp.schema import v2
from pydantic_ai import ModelRequest, ToolReturnPart, UserPromptPart

from agentpool.agents.staged_content import injected_context, is_injected
from agentpool.messaging import ChatMessage
from agentpool_server.acp_server.replay import history_to_session_updates


def _updates(request: ModelRequest) -> list[v2.SessionUpdate]:
    message = ChatMessage(content="", role="user", messages=[request])
    return list(history_to_session_updates([message]))


def _user_texts(request: ModelRequest) -> list[str]:
    return [
        block.text
        for u in _updates(request)
        if isinstance(u, v2.UserMessage) and v2.is_set(u.content)
        for block in u.content or ()
        if isinstance(block, v2.TextContent)
    ]


def test_injected_context_is_not_replayed() -> None:
    rules = injected_context("\n<context>\n# Rules\n</context>\n")
    request = ModelRequest(parts=[UserPromptPart(content=["Read the README", rules])])
    assert _user_texts(request) == ["Read the README"]


def test_context_stored_as_plain_text_is_not_replayed() -> None:
    """Sessions stored before injected context was marked."""
    legacy = "\n<context>\n# Rules\n</context>\n"
    assert is_injected(legacy)
    assert _user_texts(ModelRequest(parts=[UserPromptPart(content=["hi", legacy])])) == ["hi"]
    assert _user_texts(ModelRequest(parts=[UserPromptPart(content=legacy)])) == []


def test_tool_content_is_not_a_user_message_but_steered_messages_are() -> None:
    tool_content = (
        "# README\n\nHello.\n\n<injected-context>\nAlso check the tests\n</injected-context>"
    )
    request = ModelRequest(
        parts=[
            ToolReturnPart(tool_name="read", content="# README", tool_call_id="c1"),
            UserPromptPart(content=[tool_content]),
        ]
    )
    updates = _updates(request)

    assert any(isinstance(u, v2.ToolCallSessionUpdate) for u in updates)
    assert _user_texts(request) == ["Also check the tests"]


def test_user_text_is_never_mistaken_for_context() -> None:
    assert not is_injected("Please explain <context> tags")
    assert not is_injected("hello")
