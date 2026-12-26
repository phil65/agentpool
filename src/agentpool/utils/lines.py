"""The lines of a file, numbered as editors, ripgrep and tree-sitter do."""

from io import StringIO


def file_lines(text: str, *, keepends: bool = False) -> list[str]:
    r"""The lines of ``text``: only a line feed (or ``\r\n``) ends one.

    ``str.splitlines`` also splits at form feeds, U+2028 and others, which stand within a
    line. The numbers of the lines after one would not be those other programs show.
    """
    lines = list(StringIO(text, newline="\n"))
    if keepends:
        return lines
    return [line.removesuffix("\n").removesuffix("\r") for line in lines]
