"""Repomap references (#76.7)."""

from agentpool.repomap.tags import extract_file_tags


def test_c_files_get_references_from_the_lexer() -> None:
    """#76.7: definitions without query references fall back to the lexer's names."""
    source = "int helper(int x) { return x + 1; }\nint caller(void) { return helper(42); }\n"
    tags = extract_file_tags(source, "foo.c").tags
    assert {t.name for t in tags if t.kind == "def"} == {"helper", "caller"}
    assert "helper" in {t.name for t in tags if t.kind == "ref"}
