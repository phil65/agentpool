"""The text an answer is sent as: a structured answer (an ``output_type``) is its JSON."""

from pydantic_core import to_json


def answer_text(content: object) -> str:
    """The text of a turn's final content.

    Text is sent as it is. Any other content (a structured ``output_type``) is sent as JSON,
    since it never arrives as text events.

    Args:
        content: The final content of the turn
    """
    if isinstance(content, str):
        return content
    return to_json(content, fallback=str).decode()
