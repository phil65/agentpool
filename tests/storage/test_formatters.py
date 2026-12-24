"""Formatting conversations and statistics for output."""

from typing import Any

from pydantic_ai import RunUsage
import pytest

from agentpool.messaging import ChatMessage
from agentpool_storage.formatters import format_output, format_stats
from agentpool_storage.models import ConversationData


CONVERSATION = ConversationData(
    id="s1",
    agent="assistant",
    title=None,
    start_time="2026-01-01T10:00:00+00:00",
    messages=[ChatMessage(content="Find the invoice", role="user", session_id="s1")],
    token_usage=None,
)
STATS = format_stats(
    {"gpt-5": {"messages": 1, "usage": RunUsage(input_tokens=7), "models": {"gpt-5"}}},
    period="1d",
    group_by="model",
)


@pytest.mark.parametrize(
    ("data", "expected"),
    [(CONVERSATION, "Find the invoice"), ([CONVERSATION], "Conversation s1"), (STATS, "gpt-5")],
    ids=["conversation", "conversations", "stats"],
)
def test_text_is_returned_and_not_printed(
    data: ConversationData | list[ConversationData] | dict[str, Any],
    expected: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The /search-history command uses it in ACP servers, whose stdout is the protocol."""
    assert expected in format_output(data)
    assert capsys.readouterr().out == ""
