"""Replies split to a platform's limit, Markdown converted for it."""

import random

import pytest

from agentpool_server.chat_server.formatting import (
    _open_fence,
    markdown_for_discord,
    markdown_to_slack,
    markdown_to_telegram_html,
    split_markdown,
    tables_to_lists,
)


def test_short_text_is_one_message():
    assert split_markdown("  hello  ", 100) == ["hello"]
    assert split_markdown("", 100) == []


def test_split_prefers_paragraphs_and_keeps_the_limit():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 30 for i in range(20))
    chunks = split_markdown(text, 500)
    assert all(len(chunk) <= 500 for chunk in chunks)
    assert all(chunk.startswith("Paragraph") for chunk in chunks)
    assert " ".join(" ".join(chunks).split()) == " ".join(text.split())


def test_a_long_word_is_cut_hard():
    chunks = split_markdown("x" * 250, 100)
    assert all(len(c) <= 100 for c in chunks)
    assert "".join(chunks) == "x" * 250


def test_a_code_block_cut_in_two_is_closed_and_reopened():
    code = "\n".join(f"line_{i} = {i}" for i in range(60))
    text = f"Intro\n\n```python\n{code}\n```\n\nOutro"
    chunks = split_markdown(text, 300)
    assert len(chunks) > 2
    for chunk in chunks:
        assert len(chunk) <= 300
        assert chunk.count("```") % 2 == 0  # Every message renders on its own
    assert chunks[1].startswith("```python\n")
    assert chunks[-1].endswith("Outro")


def test_a_tiny_limit_is_refused():
    with pytest.raises(ValueError, match="too small"):
        split_markdown("text", 10)


def test_telegram_html():
    html = markdown_to_telegram_html(
        "# Title\n**bold** and *it* `a<b` [link](https://x.org/?a=1&b=2)\n"
        "- item\n```py\nif a < b:\n    pass\n```"
    )
    assert "<b>Title</b>" in html
    assert "<b>bold</b>" in html
    assert "<i>it</i>" in html
    assert "<code>a&lt;b</code>" in html
    assert '<a href="https://x.org/?a=1&amp;b=2">link</a>' in html
    assert "• item" in html
    assert '<pre><code class="language-py">if a &lt; b:\n    pass</code></pre>' in html


def test_telegram_escapes_html_in_text():
    assert markdown_to_telegram_html("1 < 2 & <script>") == "1 &lt; 2 &amp; &lt;script&gt;"


def test_tables_become_lists():
    table = "| Name | Age |\n|------|-----|\n| Ann | 3 |\n| Bob |  |"
    assert tables_to_lists(f"Before\n{table}\nAfter") == (
        "Before\n• **Name**: Ann · **Age**: 3\n• **Name**: Bob\nAfter"
    )
    assert "**Name**: Ann" in markdown_for_discord(table)


def test_slack_mrkdwn():
    converted = markdown_to_slack("**bold** [link](https://x.org)")
    assert "*bold*" in converted
    assert "<https://x.org|link>" in converted


def test_a_tilde_fence_is_closed_with_tildes():
    code = "\n".join(f"step {i}" for i in range(80))
    chunks = split_markdown(f"~~~text\n{code}\n~~~", 200)
    assert len(chunks) > 1
    assert chunks[0].endswith("\n~~~")
    assert chunks[1].startswith("~~~text\n")
    assert all(_open_fence(chunk) is None for chunk in chunks)


def test_a_long_single_line_fence_still_splits():
    """A fence line longer than the limit (no newline): bounded, and splitting ends."""
    text = "```" + "y" * 5000
    chunks = split_markdown(text, 2000)
    assert all(len(chunk) <= 2000 for chunk in chunks)
    assert sum(chunk.count("y") for chunk in chunks) >= 5000 - 20 * len(chunks)


@pytest.mark.parametrize("seed", range(40))
def test_random_markdown_splits_within_the_limit(seed: int):
    rng = random.Random(seed)
    pieces = []
    for _ in range(rng.randint(5, 40)):
        match rng.randrange(5):
            case 0:
                marker = rng.choice(["```", "````", "~~~", "`" * 30])
                info = rng.choice(["", "python", "x" * rng.randint(0, 3000)])
                body = "\n".join("z" * rng.randint(0, 300) for _ in range(rng.randint(0, 30)))
                pieces.append(f"{marker}{info}\n{body}\n{marker}")
            case 1:
                pieces.append("w" * rng.randint(0, 5000))
            case _:
                pieces.append(" ".join("word" for _ in range(rng.randint(1, 400))))
    text = "\n\n".join(pieces)
    limit = rng.choice([100, 300, 2000, 4096])
    chunks = split_markdown(text, limit)
    assert chunks
    assert all(len(chunk) <= limit for chunk in chunks)
    assert all(_open_fence(chunk) is None for chunk in chunks)
