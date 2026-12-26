"""Response utilities."""

from typing import TYPE_CHECKING, Any

from schemez import InlineSchemaDef

from agentpool_config.output_types import StructuredResponseConfig


if TYPE_CHECKING:
    from pydantic import BaseModel


def to_type(
    output_type: Any,
    # output_type: str | InlineSchemaDef | type | None,
    responses: dict[str, StructuredResponseConfig] | None = None,
) -> type[BaseModel | str]:
    match output_type:
        case str() if responses and output_type in responses:
            defn = responses[output_type]  # from defined responses
            return defn.response_schema.get_schema()
        case str():
            raise ValueError(f"Missing responses dict for response type: {output_type!r}")
        case InlineSchemaDef():
            return output_type.get_schema()
        case StructuredResponseConfig():  # inline definition
            return output_type.response_schema.get_schema()
        case None:
            return str
        case type():  # Not only models: also `dict`, `list`, ...
            return output_type
        case _:
            raise TypeError(f"Invalid output_type: {type(output_type)}")
