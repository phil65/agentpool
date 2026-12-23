"""agentic_edit applies every hunk of the model's diff, with both matchers."""

from typing import TYPE_CHECKING, Any, Literal

from pydantic_ai import RunContext, RunUsage
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel
import pytest

from agentpool import Agent
from agentpool_toolsets.fsspec_toolset import FSSpecTools
from agentpool_toolsets.fsspec_toolset.helpers import apply_diff_hunks_streaming


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


SOURCE = """\
# Größe 測試
import os
import sys


def main():
    print(sys.argv)
    unused = 1


main()
"""

CASES = [
    pytest.param(
        "<diff>\n-import os\n</diff>",
        SOURCE.replace("import os\n", ""),
        id="only removes lines",
    ),
    pytest.param(
        "<diff>\n-import os\n\n-    unused = 1\n\n-main()\n+main(1)\n</diff>",
        SOURCE
        .replace("import os\n", "")
        .replace("    unused = 1\n", "")
        .replace("\nmain()\n", "\nmain(1)\n"),
        id="removes lines, then changes one",
    ),
    pytest.param(
        "<diff>\n-import os\n+from os import path\n\n"
        "     print(sys.argv)\n-    unused = 1\n+    used = 1\n</diff>",
        SOURCE.replace("import os", "from os import path").replace("unused", "used"),
        id="changes the length before the next hunk",
    ),
    pytest.param(
        "<diff>\n-import os\n-import sys\n+import sys\n+from os import path\n</diff>",
        SOURCE.replace("import os\nimport sys", "import sys\nfrom os import path"),
        id="replaces several lines",
    ),
    pytest.param(
        "<diff>\n import sys\n+import json\n \n \n</diff>",
        SOURCE.replace("import sys\n", "import sys\nimport json\n"),
        id="ends with blank context lines",
    ),
    pytest.param(
        "<diff>\n-\n-\n+\n def main():\n</diff>",
        SOURCE.replace("\n\n\ndef main", "\n\ndef main"),
        id="removes a blank line at the start",
    ),
    pytest.param(
        "<diff>\n     unused = 1\n+\n+    return\n+\n</diff>",
        SOURCE.replace("unused = 1\n", "unused = 1\n\n    return\n\n"),
        id="adds blank lines",
    ),
]


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize("closed", [True, False], ids=["closed", "unclosed"])
@pytest.mark.parametrize("matcher", ["default", "zed"])
@pytest.mark.parametrize(("diff", "expected"), CASES)
async def test_every_hunk_is_applied(
    tmp_path: Path,
    diff: str,
    expected: str,
    matcher: Literal["zed", "default"],
    closed: bool,
    newline: str,
):
    async def stream(messages: Any, info: Any) -> AsyncIterator[str]:
        text = diff if closed else diff.removesuffix("</diff>")
        for i in range(0, len(text), 7):
            yield text[i : i + 7]

    path = tmp_path / "script.py"
    path.write_bytes(SOURCE.replace("\n", newline).encode())
    run_ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    async with Agent(name="editor", model=FunctionModel(stream_function=stream)) as agent:
        result = await FSSpecTools(edit_tool="agentic").agentic_edit(
            run_ctx, agent.get_context(), str(path), "clean up", matcher=matcher
        )
    assert result.startswith("Successfully edited")
    assert path.read_bytes() == expected.replace("\n", newline).encode()


def test_apply_diff_hunks_streaming_after_non_ascii_text():
    diff = "<diff>\n-import os\n+import json\n</diff>"
    assert apply_diff_hunks_streaming(SOURCE, diff) == SOURCE.replace("import os", "import json")
