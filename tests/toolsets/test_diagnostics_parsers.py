"""The parsers of the diagnostic tools' output."""

import json

import pytest

from agentpool_toolsets.fsspec_toolset.diagnostics import (
    BIOME,
    MYPY,
    Diagnostic,
    format_diagnostics_table,
)


SOURCE = 'const a = "é";\nif (a == 2) {\n  debugger;\n}\n'
# Biome's `biome lint --reporter=json` for SOURCE, one of its two problems
BIOME_DIAGNOSTICS = {
    "1.9": {
        "category": "lint/suspicious/noDebugger",
        "severity": "error",
        "description": "This is an unexpected use of the debugger statement.",
        "message": [
            {"elements": [], "content": "This is an unexpected use of the "},
            {"elements": ["Emphasis"], "content": "debugger"},
            {"elements": [], "content": " statement."},
        ],
        "location": {"path": {"file": "b.ts"}, "span": [32, 41], "sourceCode": SOURCE},
        "tags": ["fixable"],
        "source": None,
    },
    "2.4": {
        "severity": "error",
        "message": "This is an unexpected use of the debugger statement.",
        "category": "lint/suspicious/noDebugger",
        "location": {
            "path": "b.ts",
            "start": {"line": 3, "column": 3},
            "end": {"line": 3, "column": 12},
        },
        "advices": [],
    },
}


@pytest.mark.parametrize("version", BIOME_DIAGNOSTICS)
def test_biome_file_message_and_position(version: str):
    output = json.dumps({"summary": {}, "diagnostics": [BIOME_DIAGNOSTICS[version]]})
    assert BIOME.parse_output(output, "") == [
        Diagnostic(
            file="b.ts",
            line=3,
            column=3,
            end_line=3,
            end_column=12,
            severity="error",
            message="This is an unexpected use of the debugger statement.",
            source="biome",
            code="lint/suspicious/noDebugger",
        )
    ]


@pytest.mark.parametrize(
    "location", [None, {}, {"path": None, "span": None, "sourceCode": None}, {"path": "b.ts"}]
)
def test_biome_diagnostic_without_position(location: dict[str, object] | None):
    diagnostic = {"severity": "error", "message": "No files", "location": location}
    (found,) = BIOME.parse_output(json.dumps({"diagnostics": [diagnostic]}), "")
    assert (found.line, found.column, found.message) == (1, 1, "No files")
    assert "No files" in format_diagnostics_table([found])


def test_mypy_counts_columns_from_zero():
    line = {"file": "m.py", "line": 2, "column": 0, "end_line": 2, "end_column": 3}
    line |= {"message": "Name is not defined", "code": "name-defined", "severity": "error"}
    (found,) = MYPY.parse_output(json.dumps(line), "")
    assert (found.line, found.column, found.end_line, found.end_column) == (2, 1, 2, 4)
