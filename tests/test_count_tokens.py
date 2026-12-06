"""Token counting for any model and any text (#76.5)."""

import pytest

from agentpool.utils import token_breakdown
from agentpool.utils.count_tokens import count_tokens


@pytest.mark.parametrize("model", ["claude-sonnet-4-5", "openai:gpt-4o", "test", None])
def test_tokens_are_counted_for_any_model(model: str | None) -> None:
    assert count_tokens("hello world", model) > 0


def test_special_token_text_is_counted_as_text() -> None:
    text = "hello <|endoftext|> world"
    assert count_tokens(text) > 1
    assert token_breakdown.count_tokens(text) > 1
