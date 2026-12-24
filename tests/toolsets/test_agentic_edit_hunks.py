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


README = """\
# Title

```bash
pip install old
```

Version: 1
"""
FENCED_HUNKS = """\
-# Title
+# New title

 ```bash
-pip install old
+pip install new
 ```

-Version: 1
+Version: 2
"""
README_EDITED = README.replace("Title", "New title").replace("old", "new").replace("1", "2")


async def edit(
    path: Path,
    answer: str,
    size: int = 7,
    mode: Literal["edit", "create"] = "edit",
    matcher: Literal["zed", "default"] = "default",
) -> str:
    """Run agentic_edit with a model that streams the answer in chunks of the size."""

    async def stream(messages: Any, info: Any) -> AsyncIterator[str]:
        for i in range(0, len(answer), size):
            yield answer[i : i + size]

    run_ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    async with Agent(name="editor", model=FunctionModel(stream_function=stream)) as agent:
        return await FSSpecTools(edit_tool="agentic").agentic_edit(
            run_ctx, agent.get_context(), str(path), "update it", mode=mode, matcher=matcher
        )


@pytest.mark.parametrize("size", [1, 7, 1000])
@pytest.mark.parametrize("matcher", ["default", "zed"])
@pytest.mark.parametrize(
    "answer",
    [
        f"<diff>\n{FENCED_HUNKS}</diff>\n",
        f"```diff\n{FENCED_HUNKS}```\n- That is all\n",
    ],
    ids=["diff tag", "diff fence"],
)
async def test_code_fences_in_the_diff_do_not_end_it(
    tmp_path: Path, answer: str, matcher: Literal["zed", "default"], size: int
):
    path = tmp_path / "README.md"
    path.write_text(README)
    result = await edit(path, answer, size, matcher=matcher)
    assert result.startswith("Successfully edited")
    assert path.read_text() == README_EDITED


@pytest.mark.parametrize("closed", [True, False], ids=["closed", "unclosed"])
@pytest.mark.parametrize("matcher", ["default", "zed"])
@pytest.mark.parametrize(
    ("answer", "error"),
    [
        ("I can not do that.", "no diff"),
        ("<diff>\n-# Title\n+# New\n\n-No such line at all\n+x\n</diff>\n", "No such line at all"),
        ("<diff>\n-# Title\n+# New\n\n+Added somewhere\n</diff>\n", "Added somewhere"),
    ],
    ids=["refusal", "not found", "no context"],
)
async def test_an_edit_that_is_not_applied_is_an_error(
    tmp_path: Path, answer: str, error: str, matcher: Literal["zed", "default"], closed: bool
):
    path = tmp_path / "README.md"
    path.write_text(README)
    result = await edit(
        path, answer if closed else answer.removesuffix("</diff>\n"), matcher=matcher
    )
    assert result.startswith("Error during agentic edit")
    assert error in result
    assert path.read_text() == README


async def test_create_keeps_an_existing_file(tmp_path: Path):
    path = tmp_path / "README.md"
    path.write_text(README)
    assert "already exists" in await edit(path, "new", mode="create")
    assert path.read_text() == README
    new = tmp_path / "new.md"
    assert (await edit(new, "new", mode="create")).startswith("Successfully created")
    assert new.read_text() == "new"
