"""ast-grep fix patterns: metavariable substitution."""

from ast_grep_py import SgRoot

from agentpool_toolsets.builtin.code import _substitute_metavars


def _match(source: str, pattern: str):
    match = SgRoot(source, "python").root().find(pattern=pattern)
    assert match is not None
    return match


def test_metavar_sharing_a_prefix_with_another_is_not_clobbered() -> None:
    source = "foo(x, yy)\n"
    match = _match(source, "foo($A, $AB)")
    # Replacing `$A` first must not touch the `$A` inside `$AB`, in either order.
    assert _substitute_metavars(match, "bar($A, $AB)", source) == "bar(x, yy)"
    assert _substitute_metavars(match, "bar($AB, $A)", source) == "bar(yy, x)"


def test_multi_metavar_uses_character_offsets() -> None:
    # ast-grep reports character (not byte) offsets: non-ASCII text before the match
    # must not shift the captured span.
    source = 'x = "äöü"\nfoo(1, 2)\n'
    match = _match(source, "foo($$$ARGS)")
    assert _substitute_metavars(match, "bar($$$ARGS)", source) == "bar(1, 2)"


def test_unknown_metavar_is_left_as_is() -> None:
    source = "foo(x)\n"
    match = _match(source, "foo($A)")
    assert _substitute_metavars(match, "bar($A, $MISSING)", source) == "bar(x, $MISSING)"


def test_an_empty_multi_metavar_becomes_nothing() -> None:
    """#75.7: ``$$$ARGS`` that matched no node is substituted with nothing."""
    from agentpool_toolsets.builtin.code import _rule_metavars

    source = "foo()\n"
    match = _match(source, "foo($$$ARGS)")
    defined = _rule_metavars({"pattern": "foo($$$ARGS)"})
    assert defined == {"ARGS"}
    assert _substitute_metavars(match, "bar($$$ARGS)", source, defined) == "bar()"
    assert _substitute_metavars(match, "bar($$$OTHER)", source, defined) == "bar($$$OTHER)"
