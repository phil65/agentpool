"""Agent replies for chat platforms: split to a platform's length limit, Markdown converted."""

import html
import re


_FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_TABLE = re.compile(r"(?m)^\|.*\|[ \t]*$(?:\n\|[\s:|-]*\|[ \t]*$)(?:\n\|.*\|[ \t]*$)*")
_MIN_LIMIT = 100
MAX_INFO_CHARS = 20
"""Longer info strings of a fence are cut where a code block is reopened."""
MAX_MARKER_CHARS = 16
"""Longer fence markers are reopened shorter (the original closing line still closes)."""


def _open_fence(text: str) -> tuple[str, str] | None:
    """The fence still open at the end of ``text``: its opening line and its marker.

    A fence is closed by a line of the same character, at least as long, and nothing but
    whitespace after it.
    """
    opener: tuple[str, str] | None = None
    for line in text.splitlines():
        if (match := _FENCE.match(line)) is None:
            continue
        marker, rest = match.groups()
        if opener is None:
            short = marker[:MAX_MARKER_CHARS]
            opener = (f"{short}{rest.strip()[:MAX_INFO_CHARS]}", short)
        elif marker[0] == opener[1][0] and len(marker) >= len(opener[1]) and not rest.strip():
            opener = None
    return opener


def _cut(text: str, budget: int) -> tuple[int, int]:
    """Where to cut ``text`` to at most ``budget`` characters: (end, separator length).

    Prefers a paragraph break, then a line break, then a space; else cuts hard.
    """
    window = text[: budget + 1]
    for separator in ("\n\n", "\n", " "):
        position = window.rfind(separator, 0, budget + 1)
        if position > budget // 4:  # Not a tiny first chunk for one long word
            return position, len(separator)
    return budget, 0


def split_markdown(text: str, limit: int) -> list[str]:
    """Split ``text`` into messages of at most ``limit`` characters.

    Cuts at paragraph breaks, line breaks or spaces where it can. A code block cut in two
    is closed at the end of one message and opened again (with its language, cut to
    ``MAX_INFO_CHARS``) in the next, so each message renders on its own. Every message
    takes new text (its prefix and closing fence are bounded), so splitting always ends.
    """
    if limit < _MIN_LIMIT:
        msg = f"Message limit {limit} is too small (at least {_MIN_LIMIT})"
        raise ValueError(msg)
    text = text.strip()
    if len(text) <= limit:
        return [text] if text else []
    chunks: list[str] = []
    fence: tuple[str, str] | None = None
    rest = text
    reserve = 1 + MAX_MARKER_CHARS  # A closing fence: newline and marker
    while rest:
        prefix = f"{fence[0]}\n" if fence else ""
        if len(prefix) + len(rest) <= limit:
            chunks.append(prefix + rest)
            break
        budget = limit - len(prefix) - reserve  # At least 46 characters of new text
        end, skip = _cut(rest, budget)
        body = prefix + rest[:end].rstrip("\n")
        rest = rest[end + skip :]
        fence = _open_fence(body)
        if fence is not None:
            body += f"\n{fence[1]}"
        chunks.append(body)
    return [chunk for chunk in chunks if chunk.strip()]


def tables_to_lists(text: str, *, bold: str = "**") -> str:
    """Markdown tables as lists ("**Header**: value · ..."), for chats that show no tables."""

    def convert(match: re.Match[str]) -> str:
        lines = [line.strip() for line in match.group(0).strip().splitlines() if line.strip()]
        headers = [cell.strip() for cell in lines[0].strip("|").split("|")]
        rows: list[str] = []
        for line in lines[2:]:
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            cells = (cells + [""] * len(headers))[: len(headers)]
            parts = [f"{bold}{h}{bold}: {c}" for h, c in zip(headers, cells, strict=True) if c]
            if parts:
                rows.append("• " + " · ".join(parts))
        return "\n".join(rows)

    return _TABLE.sub(convert, text)


def markdown_to_telegram_html(text: str) -> str:
    """Markdown as the HTML subset Telegram renders (``parse_mode="HTML"``)."""
    if not text:
        return ""
    blocks: list[str] = []

    def save_block(match: re.Match[str]) -> str:
        language, code = match.group(1), match.group(2)
        escaped = html.escape(code.rstrip("\n"), quote=False)
        attr = f' class="language-{html.escape(language)}"' if language else ""
        blocks.append(f"<pre><code{attr}>{escaped}</code></pre>")
        return f"\x00B{len(blocks) - 1}\x00"

    text = re.sub(r"```([\w+-]*)\n?([\s\S]*?)```", save_block, text)
    inline: list[str] = []

    def save_inline(match: re.Match[str]) -> str:
        inline.append(f"<code>{html.escape(match.group(1), quote=False)}</code>")
        return f"\x00I{len(inline) - 1}\x00"

    text = re.sub(r"`([^`\n]+)`", save_inline, text)
    text = tables_to_lists(text)
    text = html.escape(text, quote=False)
    text = re.sub(r"^#{1,6}\s+(.+)$", r"<b>\1</b>", text, flags=re.MULTILINE)
    text = re.sub(r"^&gt;\s?(.*)$", r"<blockquote>\1</blockquote>", text, flags=re.MULTILINE)
    text = text.replace("</blockquote>\n<blockquote>", "\n")

    def link(match: re.Match[str]) -> str:
        return f'<a href="{match.group(2).replace(chr(34), "%22")}">{match.group(1)}</a>'

    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", link, text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"__(.+?)__", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)([^*\n]+?)\*(?![\w*])", r"<i>\1</i>", text)
    text = re.sub(r"(?<![\w_])_(?!\s)([^_\n]+?)_(?![\w_])", r"<i>\1</i>", text)
    text = re.sub(r"~~(.+?)~~", r"<s>\1</s>", text)
    text = re.sub(r"^(\s*)[-*]\s+", r"\1• ", text, flags=re.MULTILINE)
    for index, code in enumerate(inline):
        text = text.replace(f"\x00I{index}\x00", code)
    for index, block in enumerate(blocks):
        text = text.replace(f"\x00B{index}\x00", block)
    return text


def markdown_to_slack(text: str) -> str:
    """Markdown as Slack mrkdwn (tables as lists)."""
    if not text:
        return ""
    from slackify_markdown import slackify_markdown

    converted: str = slackify_markdown(tables_to_lists(text))
    return converted


def markdown_for_discord(text: str) -> str:
    """Markdown for Discord: it renders Markdown itself, but no tables."""
    return tables_to_lists(text)
