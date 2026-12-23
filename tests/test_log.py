"""Logged exceptions render as plain tracebacks: rich ones take seconds and block the loop."""

import logging
import sys
from typing import TYPE_CHECKING

import pytest
import structlog

from agentpool import log
from agentpool_cli import log as cli_log


if TYPE_CHECKING:
    from types import ModuleType


def _explode() -> None:
    raise RuntimeError("tool exploded")


@pytest.mark.parametrize("module", [log, cli_log])
def test_the_console_renderer_renders_plain_tracebacks(
    monkeypatch: pytest.MonkeyPatch, module: ModuleType
) -> None:
    saved = structlog.get_config()
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    monkeypatch.setattr(module, "_LOGGING_CONFIGURED", False)
    try:
        module.configure_logging("INFO", use_colors=True)
        renderer = structlog.get_config()["processors"][-1]
    finally:
        structlog.configure(**saved)
        root.handlers[:] = handlers
        root.setLevel(level)
    assert isinstance(renderer, structlog.dev.ConsoleRenderer)
    try:
        _explode()
    except RuntimeError:
        event = {"event": "Agent stream failed", "exc_info": sys.exc_info()}
        output = renderer(None, "error", event)
    assert isinstance(output, str)
    assert "Traceback (most recent call last)" in output
    assert "RuntimeError: tool exploded" in output
    assert "╭" not in output  # rich's framed traceback
