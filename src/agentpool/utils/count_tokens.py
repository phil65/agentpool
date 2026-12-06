"""Token counting utilities with fallback strategies."""

from functools import cache
from importlib.util import find_spec
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import tiktoken


DEFAULT_TOKEN_MODEL = "o4-mini"
FALLBACK_ENCODING = "cl100k_base"
"""For models tiktoken doesn't know (other providers' models)."""


@cache
def tiktoken_encoding(model: str | None = None) -> tiktoken.Encoding:
    """The tiktoken encoding of ``model`` (provider prefixes allowed), else a generic one."""
    import tiktoken

    name = (model or DEFAULT_TOKEN_MODEL).rsplit(":", 1)[-1].rsplit("/", 1)[-1]
    try:
        return tiktoken.encoding_for_model(name)
    except KeyError:
        return tiktoken.get_encoding(FALLBACK_ENCODING)


def encoded_length(text: str, model: str | None = None) -> int:
    """Tokens of ``text`` with tiktoken; special-token text counts as plain text."""
    return len(tiktoken_encoding(model).encode(text, disallowed_special=()))


def count_tokens(text: str, model: str | None = None) -> int:
    """Count tokens in text with fallback strategy.

    Args:
        text: Text to count tokens for
        model: Optional model name for tiktoken (ignored in fallback)

    Returns:
        Estimated token count
    """
    if find_spec("tiktoken"):
        return encoded_length(text, model)
    return len(text.split()) + len(text) // 4
