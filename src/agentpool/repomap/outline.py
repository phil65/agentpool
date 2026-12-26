"""Single-file outline generation - centralized entry point."""

from bisect import bisect_left
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from fsspec.asyn import AsyncFileSystem
    from tree_sitter import Node

from agentpool.repomap.languages import filename_to_grammar, get_parser, is_language_supported
from agentpool.repomap.tags import BODY_NODE_TYPES, get_tags_from_content
from agentpool.utils.lines import file_lines


MAX_HEADER_LINES = 10
"""Lines shown of a scope's opening node when it spans more than that."""


async def generate_file_outline(
    path: str | Path,
    fs: AsyncFileSystem | None = None,
    content: str | None = None,
    max_tokens: int = 2048,
) -> str | None:
    """Generate structure outline for a file - universal entry point.

    This is the centralized function that all tools and context generation
    should use for creating file outlines.

    Args:
        path: File path (for language detection and display)
        fs: Optional filesystem (if not provided and content is None, reads from path)
        content: Optional pre-loaded content (avoids re-reading file)
        max_tokens: Maximum tokens for output (approximate)

    Returns:
        Outline string with structure map, or None if language not supported
    """
    path_str = str(path)

    # Check language support first
    if not is_language_supported(Path(path_str).name):
        return None

    # Get content if not provided
    if content is None:
        if fs is not None:
            # Read from filesystem
            try:
                data = await fs._cat_file(path_str)
                content = data.decode("utf-8", errors="ignore") if isinstance(data, bytes) else data
            except Exception:  # noqa: BLE001
                return None
        else:
            # Read from local path
            try:
                content = Path(path_str).read_text(encoding="utf-8", errors="ignore")
            except Exception:  # noqa: BLE001
                return None

    # Generate outline from content
    return get_file_map_from_content(content, Path(path_str).name, max_tokens=max_tokens)


def get_file_map_from_content(content: str, filename: str, max_tokens: int = 2048) -> str | None:
    """Generate structure map from content without filesystem IO.

    Pure function for generating a file structure map when you already
    have the content in memory (e.g., from ACP embedded resources).

    Args:
        content: File content as string
        filename: Filename for language detection (e.g. "foo.py", "src/main.rs")
        max_tokens: Maximum tokens for output (approximate)

    Returns:
        Formatted structure map or None if language not supported
    """
    if not is_language_supported(filename) or not (grammar := filename_to_grammar(filename)):
        return None

    # Get definition tags
    tags = get_tags_from_content(content, filename)
    def_tags = [t for t in tags if t.kind == "def"]

    if not def_tags:
        return None

    # Build line ranges for rendering
    lois: list[int] = []
    line_ranges: dict[int, int] = {}

    for tag in def_tags:
        if tag.signature_end_line >= tag.line:
            lois.extend(range(tag.line, tag.signature_end_line + 1))
        else:
            lois.append(tag.line)
        if tag.end_line >= 0:
            line_ranges[tag.line] = tag.end_line

    # Show the definition lines with the lines that open their enclosing scopes
    code = content if content.endswith("\n") else content + "\n"
    source_lines = file_lines(code)
    tree = get_parser(grammar).parse(bytes(code, "utf8"))
    show_lines = _lines_to_show(tree.root_node, source_lines, set(lois))
    tree_output = _render_with_line_ranges(source_lines, show_lines, line_ranges)
    # Build final output with header
    lines = content.count("\n") + 1
    tokens_approx = len(tree_output) // 4
    header = (
        f"# File: {filename} ({lines} lines)\n"
        f"# Structure map (~{tokens_approx} tokens). Use read with line/limit for details.\n\n"
    )
    result = header + f"{filename}:\n" + tree_output
    # Truncate if needed
    max_chars = max_tokens * 4
    if len(result) > max_chars:
        result = result[:max_chars] + "\n... [truncated]\n"
    return result


def _lines_to_show(root: Node, source_lines: list[str], lois: set[int]) -> set[int]:
    """Pick the lines of an outline: the lines of interest plus their scopes' headers.

    A scope is a syntax node; its header is the line it starts on. A wrapped opener
    (a parameter list, a condition, a decorator's arguments over several lines) is shown
    too: when several multi-line nodes start on that line and the smallest ends before
    the largest, the header is the smallest without its last line (at most
    ``MAX_HEADER_LINES``). Body blocks don't count: ``function f() {`` opens its body
    on the header line, and that body is not a header.
    A header on the file's first line is not added. Gaps of one line and the blank
    line after a shown line are filled in.

    Based on the selection grep-ast's ``TreeContext`` makes with parent context only
    (https://github.com/paul-gauthier/grep-ast, Apache-2.0). That one takes the
    smallest node whatever it is, which shows up to ten body lines per brace-language
    definition.

    Args:
        root: Root node of the parsed file
        source_lines: The file's lines
        lois: Lines of interest (0-based)
    """
    if not lois:
        return set()
    ordered_lois = sorted(lois)
    openers: dict[int, list[int]] = {}  # start line -> sizes of the multi-line nodes there
    scope_starts: set[int] = set()  # start lines of the nodes around a line of interest
    stack = [root]
    while stack:
        node = stack.pop()
        start, end = node.start_point[0], node.end_point[0]
        if end > start and node.type not in BODY_NODE_TYPES:
            openers.setdefault(start, []).append(end - start)
        position = bisect_left(ordered_lois, start)
        if position < len(ordered_lois) and ordered_lois[position] <= end:
            scope_starts.add(start)
        stack.extend(node.children)

    show = set(lois)
    for start in scope_starts:
        if start == 0:
            continue
        sizes = openers.get(start, [])
        if len(sizes) > 1 and (smallest := min(sizes)) < max(sizes):
            show.update(range(start, start + min(smallest, MAX_HEADER_LINES)))
        else:
            show.add(start)

    for line, following in pairwise(sorted(show)):
        if following == line + 2:
            show.add(line + 1)
    for i, text in enumerate(source_lines[:-1]):
        if i in show and text.strip() and not source_lines[i + 1].strip():
            show.add(i + 1)
    return show


def _render_with_line_ranges(
    source_lines: list[str], show_lines: set[int], line_ranges: dict[int, int]
) -> str:
    """Render the shown lines, marking definitions with their line ranges.

    Each shown definition line gets ``# [start-end]`` (1-based). The source line
    index is kept while rendering, so identical signatures (e.g. several
    ``__init__``) get their own ranges.

    Args:
        source_lines: The file's lines
        show_lines: Lines to show (0-based); a run of other lines becomes ``⋮``
        line_ranges: Definition start line -> end line (0-based)
    """
    out: list[str] = []
    dots = 0 not in show_lines
    for i, line in enumerate(source_lines):
        if i not in show_lines:
            if dots:
                out.append("⋮")
                dots = False
            continue
        rendered = f"│{line}"
        if (end := line_ranges.get(i)) is not None:
            span = f"{i + 1}-{end + 1}" if end > i else f"{i + 1}"
            rendered += f"  # [{span}]"
        out.append(rendered)
        dots = True
    return "".join(f"{line}\n" for line in out)
