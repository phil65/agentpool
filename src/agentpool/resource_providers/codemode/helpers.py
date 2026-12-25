"""Prepare LLM output to be in proper shape and executable."""

import ast
from contextvars import ContextVar
import functools
import inspect
from typing import TYPE_CHECKING, Any

from agentpool.log import get_logger


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from schemez import ToolsetCodeGenerator

    from agentpool.agents.context import AgentContext
    from agentpool.tools import Tool

logger = get_logger(__name__)

_current_agent_ctx: ContextVar[AgentContext | None] = ContextVar("codemode_agent_ctx", default=None)


def validate_code(python_code: str) -> None:
    """Validate code structure and raise ModelRetry for fixable issues."""
    from pydantic_ai import ModelRetry

    code = python_code.strip()
    try:
        ast.parse(code)
    except SyntaxError as e:
        msg = f"Invalid code syntax: {e}"
        logger.info("Invalid code", code=code)
        raise ModelRetry(msg) from None
    else:
        if "async def main(" not in code:
            logger.info("Code not in async def main()", code=code)
            msg = (
                "Code must be wrapped in 'async def main():' function. "
                "Please rewrite your code like:\n"
                "async def main():\n"
                "    # your code here\n"
                "    return result"
            )
            raise ModelRetry(msg)

        # Check if code contains a return statement
        if "return " not in code:
            logger.info("Code does not contain a return statement", code=code)
            msg = "The main() function should return a value."
            raise ModelRetry(msg)


def tools_to_codegen(
    tools: Sequence[Tool],
    include_docstrings: bool = True,
) -> ToolsetCodeGenerator:
    """Create a ToolsetCodeGenerator from a sequence of Tools.

    A tool's schema override (an MCP tool's input schema) is its signature. A tool whose
    parameters can't be Python parameters (``from``, ``max-results``, ``model_config``) is
    left out, with a
    warning: generated code could not pass them.

    Args:
        tools: Tools to generate code for
        include_docstrings: Include function docstrings in documentation

    Returns:
        ToolsetCodeGenerator instance
    """
    from pydantic_ai import RunContext
    from schemez import FunctionSchema, ToolCodeGenerator, ToolsetCodeGenerator, create_schema

    from agentpool.agents.context import AgentContext
    from agentpool.mcp_server.client import MCP_OUTPUT_SCHEMA

    generators = []
    for t in tools:
        fn = t.get_callable()
        if t.schema_override:
            schema = FunctionSchema.from_dict({**t.schema_override, "name": t.name})
            if output_schema := t.meta.get(MCP_OUTPUT_SCHEMA):
                returns = _mcp_return_schema(output_schema)
                schema = schema.model_copy(update={"returns": returns})
            elif t.source == "mcp":  # Then it answers with text (or other content)
                schema = schema.model_copy(update={"returns": {}})
        else:
            schema = create_schema(
                fn,
                name_override=t.name,
                description_override=t.description,
                mode="openai",
                exclude_types=[AgentContext, RunContext],
            )
        try:
            schema.to_python_signature()
        except (ValueError, TypeError) as e:  # e.g. `from`, `max-results`, `model_config`
            logger.warning("Tool left out of code mode", tool=t.name, reason=str(e))
            continue
        callable_ = _returning_values(fn)
        generators.append(
            ToolCodeGenerator(schema=schema, callable=callable_, name_override=t.name)
        )
    return ToolsetCodeGenerator(generators, include_docstrings)


def tool_value(result: Any) -> Any:
    """The value a script gets from a tool call: what the stub's return type promises.

    A pydantic-ai ``ToolReturn`` gives its ``return_value`` (its extra content is for a
    model, not for code), an agentpool ``ToolResult`` its structured content, else its
    content. Errors are not results: they are raised in the script.
    """
    from pydantic_ai import ToolReturn

    from agentpool.tools.base import ToolResult

    match result:
        case ToolReturn(return_value=value):
            return value
        case ToolResult(structured_content=structured, content=content):
            return content if structured is None else structured
        case _:
            return result


def _returning_values(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a tool's callable so that it returns ``tool_value`` of its result.

    If the callable takes an ``AgentContext`` parameter and none was passed by the caller
    (e.g. a remote tool server HTTP call), injects the current execution's context from
    ``_current_agent_ctx``.
    """
    from agentpool.agents.context import AgentContext
    from agentpool.utils.inspection import get_argument_key

    ctx_key = get_argument_key(fn, AgentContext)

    @functools.wraps(fn)
    async def call(*args: Any, **kwargs: Any) -> Any:
        if (
            isinstance(ctx_key, str)
            and ctx_key not in kwargs
            and (ctx := _current_agent_ctx.get()) is not None
        ):
            kwargs[ctx_key] = ctx
        result = fn(*args, **kwargs)
        if inspect.isawaitable(result):
            result = await result
        return tool_value(result)

    return call


def _mcp_return_schema(output_schema: dict[str, Any]) -> dict[str, Any]:
    """Schema of what calling an MCP tool with this output schema returns.

    FastMCP wraps a result that isn't an object as ``{"result": ...}`` and its client
    unwraps it again.
    """
    if output_schema.get("x-fastmcp-wrap-result"):
        return output_schema.get("properties", {}).get("result", {})
    return output_schema
