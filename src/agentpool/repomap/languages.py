"""Language support utilities for tree-sitter."""

from pathlib import Path
from typing import TYPE_CHECKING, cast


if TYPE_CHECKING:
    from tree_sitter import Language, Parser


QUERY_DIRS = ("tree-sitter-language-pack", "tree-sitter-languages")
"""Query folders under ``repomap/queries``, in lookup order.

``tree-sitter-language-pack`` holds the maintained queries; the older
``tree-sitter-languages`` set covers languages the first one lacks
(e.g. TypeScript, Kotlin, PHP, Scala).
"""

QUERY_ALIASES = {"tsx": "typescript"}
"""Grammars that share another language's tag query."""

GRAMMARS = {
    ".ino": "arduino",
    ".c": "c",
    ".h": "c",
    ".chatito": "chatito",
    ".clj": "clojure",
    ".cljc": "clojure",
    ".cljs": "clojure",
    ".edn": "clojure",
    ".cl": "commonlisp",
    ".lisp": "commonlisp",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".h++": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
    ".cs": "csharp",
    ".d": "d",
    ".dart": "dart",
    ".el": "elisp",
    ".ex": "elixir",
    ".exs": "elixir",
    ".elm": "elm",
    ".f": "fortran",
    ".f03": "fortran",
    ".f08": "fortran",
    ".f90": "fortran",
    ".f95": "fortran",
    ".gleam": "gleam",
    ".go": "go",
    ".hs": "haskell",
    ".hcl": "hcl",
    ".tf": "hcl",
    ".tfvars": "hcl",
    ".java": "java",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".lua": "lua",
    ".m": "matlab",
    ".mat": "matlab",
    ".ml": "ocaml",
    ".mli": "ocaml_interface",
    ".php": "php",
    ".pony": "pony",
    ".properties": "properties",
    ".py": "python",
    ".R": "r",
    ".r": "r",
    ".rkt": "racket",
    ".rb": "ruby",
    ".rs": "rust",
    ".sc": "scala",
    ".scala": "scala",
    ".sol": "solidity",
    ".swift": "swift",
    ".tsx": "tsx",  # not "typescript": that grammar cannot parse JSX
    ".ts": "typescript",
    ".rules": "udev",
}
"""File extension -> tree-sitter grammar, for the grammars that have a tag query here.

An extension belongs in this table only together with a ``<grammar>-tags.scm`` file
(or a ``QUERY_ALIASES`` entry) under ``repomap/queries``.
"""


def filename_to_grammar(fname: str) -> str | None:
    """Get the tree-sitter grammar for a filename.

    Args:
        fname: Filename (e.g. "foo.py", "src/App.tsx")

    Returns:
        Grammar name, or None if the file type is unknown
    """
    return GRAMMARS.get(Path(fname).suffix)


def get_language(grammar: str) -> Language:
    """Get a grammar's tree-sitter language (fetched on first use by the language pack)."""
    from tree_sitter_language_pack import SupportedLanguage, get_language

    return get_language(cast(SupportedLanguage, grammar))


def get_parser(grammar: str) -> Parser:
    """Get a new tree-sitter parser for a grammar."""
    from tree_sitter import Parser

    return Parser(get_language(grammar))


def get_scm_fname(lang: str) -> Path | None:
    """Get path to tree-sitter query file for a language.

    Args:
        lang: Grammar name (e.g. "python", "tsx")

    Returns:
        Path to the first matching .scm query file, or None if there is none
    """
    from importlib import resources

    fname = f"{QUERY_ALIASES.get(lang, lang)}-tags.scm"
    queries = resources.files("agentpool") / "repomap" / "queries"
    for folder in QUERY_DIRS:
        ref = queries / folder / fname
        if ref.is_file():
            with resources.as_file(ref) as path:
                return path
    return None


def get_supported_languages() -> set[str]:
    """Get set of languages that have tree-sitter tag support.

    Returns:
        Set of language identifiers that have query files
    """
    return {lang for lang in set(GRAMMARS.values()) if get_scm_fname(lang)}


def is_language_supported(fname: str) -> bool:
    """Check if a file's language supports tree-sitter tags.

    Args:
        fname: Filename (e.g. "foo.py", "main.rs")

    Returns:
        True if language is supported for tag extraction
    """
    lang = filename_to_grammar(fname)
    return lang is not None and get_scm_fname(lang) is not None


def get_supported_languages_md() -> str:
    """Generate markdown table of supported languages."""
    supported = get_supported_languages()
    # Group by language
    lang_exts: dict[str, list[str]] = {}
    for ext, grammar in GRAMMARS.items():
        if grammar in supported:
            lang_exts.setdefault(grammar, []).append(ext)

    # Build markdown table
    lines = ["| Language | Extensions |", "|----------|------------|"]
    for lang in sorted(lang_exts):
        exts = ", ".join(f"`{e}`" for e in sorted(lang_exts[lang]))
        lines.append(f"| {lang} | {exts} |")

    return "\n".join(lines)
