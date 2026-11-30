"""apply_structured_edits() edge cases."""

from pydantic_ai import ModelRetry
import pytest

from agentpool_toolsets.fsspec_toolset.helpers import apply_structured_edits


def test_empty_edits_block_leaves_content_unchanged() -> None:
    original = "a = 1\n"
    assert apply_structured_edits(original, "<edits></edits>") == original


def test_unmatched_edit_asks_for_a_retry() -> None:
    response = "<edits><old_text>missing</old_text><new_text>x</new_text></edits>"
    with pytest.raises(ModelRetry):
        apply_structured_edits("a = 1\n", response)


def test_applies_a_unique_edit() -> None:
    response = "<edits><old_text>a = 1</old_text><new_text>a = 2</new_text></edits>"
    assert apply_structured_edits("a = 1\n", response) == "a = 2\n"
