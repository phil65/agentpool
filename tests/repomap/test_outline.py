"""Tests for repomap structure outlines."""

from typing import TYPE_CHECKING

from agentpool.repomap import languages
from agentpool.repomap.languages import (
    GRAMMARS,
    filename_to_grammar,
    get_parser,
    get_supported_languages,
)
from agentpool.repomap.outline import _lines_to_show, get_file_map_from_content
from agentpool.repomap.tags import get_tags_from_content


if TYPE_CHECKING:
    from pathlib import Path

    import pytest


TS_SOURCE = """\
export interface Shape {
  area(): number;
}

export class Circle implements Shape {
  constructor(private r: number) {}
  area(): number {
    return Math.PI * this.r ** 2;
  }
}

export function total(shapes: Shape[]): number {
  return shapes.reduce((s, x) => s + x.area(), 0);
}
"""

TSX_SOURCE = """\
interface Props {
  label: string;
}

export function Button({ label }: Props) {
  return <button>{label}</button>;
}
"""

PY_SOURCE = """\
class A:
    def __init__(self) -> None:
        self.x = 1


class B:
    def __init__(self) -> None:
        self.y = 2
"""

WRAPPED_SCOPE_SOURCE = """\
import sys

if (
    sys.platform == "win32"
    and sys.version_info >= (3, 14)
):

    def helper() -> int:
        return 1
"""

BRACES_SOURCE = """\
export function total(shapes: number[]): number {
  let sum = 0;
  for (const shape of shapes) {
    sum += shape;
  }
  if (sum > 10) {
    return 10;
  } else {
    return sum;
  }
}

export function wrapped(
  first: number,
  second: number,
): number {
  return first + second;
}

export class Circle {
  constructor(private r: number) {}

  area(): number {
    const squared = this.r ** 2;
    return Math.PI * squared;
  }
}

describe("shapes", () => {
  const circle = new Circle(1);

  function helper(): number {
    return circle.area();
  }
});
"""

PY_BODIES_SOURCE = """\
class First:
    def method(self) -> int:
        value = 1
        other = 2
        return value + other

    def second(self) -> int:
        return 2


class Documented:
    \"\"\"A documented class.

    More about it.
    And more.
    \"\"\"

    def method(self) -> int:
        return 1
"""


def _outline_lines(content: str, filename: str) -> list[str]:
    outline = get_file_map_from_content(content, filename)
    assert outline is not None
    return outline.split(f"{filename}:\n", 1)[1].splitlines()


def _shown(source: str, lois: set[int]) -> set[int]:
    root = get_parser("python").parse(source.encode()).root_node
    return _lines_to_show(root, source.splitlines(), lois)


def _defs(content: str, filename: str) -> set[str]:
    return {t.name for t in get_tags_from_content(content, filename) if t.kind == "def"}


def test_typescript_definitions():
    assert {"Shape", "Circle", "area", "total"} <= _defs(TS_SOURCE, "shapes.ts")
    outline = get_file_map_from_content(TS_SOURCE, "shapes.ts")
    assert outline is not None
    assert "export class Circle implements Shape {  # [5-10]" in outline
    assert "export function total(shapes: Shape[]): number {  # [12-14]" in outline


def test_tsx_uses_the_tsx_grammar():
    assert filename_to_grammar("App.tsx") == "tsx"
    assert filename_to_grammar("app.ts") == "typescript"
    assert {"Props", "Button"} <= _defs(TSX_SOURCE, "App.tsx")
    outline = get_file_map_from_content(TSX_SOURCE, "App.tsx")
    assert outline is not None
    assert "│export function Button({ label }: Props) {  # [5-7]" in outline


def test_a_body_that_opens_on_the_header_line_is_not_shown():
    assert _outline_lines(BRACES_SOURCE, "shapes.ts") == [
        "│export function total(shapes: number[]): number {  # [1-11]",
        "⋮",
        "│export function wrapped(  # [13-18]",
        "│  first: number,",
        "│  second: number,",
        "⋮",
        "│export class Circle {  # [20-27]",
        "│  constructor(private r: number) {}  # [21]",
        "│",
        "│  area(): number {  # [23-26]",
        "⋮",
        '│describe("shapes", () => {',
        "⋮",
        "│  function helper(): number {  # [32-34]",
        "⋮",
    ]


def test_a_class_body_shows_its_first_line_only():
    assert _outline_lines(PY_BODIES_SOURCE, "mod.py") == [
        "│class First:  # [1-8]",
        "│    def method(self) -> int:  # [2-5]",
        "⋮",
        "│    def second(self) -> int:  # [7-8]",
        "⋮",
        "│class Documented:  # [11-19]",
        '│    """A documented class.',
        "│",
        "⋮",
        "│    def method(self) -> int:  # [18-19]",
        "⋮",
    ]


def test_a_wrapped_scope_header_is_shown_without_its_last_line():
    assert _outline_lines(WRAPPED_SCOPE_SOURCE, "mod.py") == [
        "⋮",
        "│if (",
        '│    sys.platform == "win32"',
        "│    and sys.version_info >= (3, 14)",
        "⋮",
        "│    def helper() -> int:  # [8-9]",
        "⋮",
    ]


def test_a_scope_on_the_first_line_is_not_shown():
    source = "class A:\n    def f(self):\n        pass\n"
    assert _shown(source, {1}) == {1}


def test_one_line_gaps_and_the_blank_line_after_a_shown_line_are_filled():
    source = "a = 1\nb = 2\nc = 3\n\nd = 4\ne = 5\n"
    assert _shown(source, {0, 2}) == {0, 1, 2, 3}


def test_no_lines_of_interest_show_nothing():
    assert _shown("a = 1\n", set()) == set()


def test_every_extension_has_a_tag_query():
    assert set(GRAMMARS.values()) == get_supported_languages()


def test_identical_signatures_get_their_own_line_ranges():
    outline = get_file_map_from_content(PY_SOURCE, "mod.py")
    assert outline is not None
    init_lines = [line for line in outline.splitlines() if "def __init__" in line]
    assert init_lines == [
        "│    def __init__(self) -> None:  # [2-3]",
        "│    def __init__(self) -> None:  # [7-8]",
    ]


def test_languages_from_the_fallback_query_folder_are_supported():
    supported = get_supported_languages()
    assert {"typescript", "tsx", "kotlin", "php", "scala", "python"} <= supported


def test_query_not_matching_the_grammar_yields_no_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    broken = tmp_path / "python-tags.scm"
    broken.write_text("(no_such_node) @name.definition.class", encoding="utf-8")
    monkeypatch.setattr(languages, "get_scm_fname", lambda lang: broken)
    assert get_tags_from_content(PY_SOURCE, "mod.py") == []


def test_form_feeds_do_not_shift_the_lines():
    """Tree-sitter counts line feeds only; other line boundaries stand within a line."""
    foo = "class Foo:\n    def bar(self):\n        return '\u2028'\n"
    source = f"import os\n\f\n{foo}\f\ndef baz():\n    pass\n"
    outline = get_file_map_from_content(source, "m.py")
    assert outline is not None
    for shown in ("class Foo:  # [3-5]", "def bar(self):  # [4-5]", "def baz():  # [7-8]"):
        assert shown in outline
