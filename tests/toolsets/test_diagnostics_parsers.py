"""The parsers of the diagnostic tools' output."""

import json

from exxec.local_provider import LocalExecutionEnvironment
import pytest

from agentpool_toolsets.fsspec_toolset.diagnostics import (
    BIOME,
    CARGO,
    MYPY,
    Diagnostic,
    DiagnosticsConfig,
    DiagnosticsManager,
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


def _cargo_line(level: str, message: str, *, spans: list[dict[str, object]]) -> str:
    code = {"code": "E0308"} if spans else None
    data = {"level": level, "message": message, "code": code, "spans": spans}
    return json.dumps({"reason": "compiler-message", "message": data})


def test_cargo_messages():
    """The primary span counts, summaries don't, and the same message comes once."""

    def span(line: int, *, primary: bool, label: str) -> dict[str, object]:
        return {
            "file_name": "src/lib.rs",
            "line_start": line,
            "line_end": line,
            "column_start": 5,
            "column_end": 8,
            "is_primary": primary,
            "label": label,
        }

    spans = [
        span(1, primary=False, label="expected because of return type"),
        span(3, primary=True, label="expected `i32`, found `&str`"),
    ]
    error = _cargo_line("error", "mismatched types", spans=spans)
    summary = _cargo_line("failure-note", "For more information, try ...", spans=[])
    finished = json.dumps({"reason": "build-finished", "success": False})
    output = f"{error}\n{error}\n{summary}\n{finished}\nfrom a build script"
    assert CARGO.parse_output(output, "") == [
        Diagnostic(
            file="src/lib.rs",
            line=3,
            column=5,
            end_line=3,
            end_column=8,
            severity="error",
            message="mismatched types: expected `i32`, found `&str`",
            source="cargo",
            code="E0308",
        )
    ]


@pytest.mark.parametrize(
    ("files", "windows", "folder"),
    [
        (["/w/my crate/src/lib.rs"], False, "cd -- '/w/my crate/src' && "),
        (["/w/a/src/lib.rs", "/w/b/src/lib.rs"], False, "cd -- /w && "),
        (["-x/lib.rs"], False, "cd -- -x && "),
        (["lib.rs"], False, ""),
        (["/w/$(id)/lib.rs"], False, "cd -- '/w/$(id)' && "),
        (["C:\\my crate\\src\\lib.rs"], True, 'cd /d "C:/my crate/src" && '),
    ],
)
def test_cargo_runs_in_the_folder_of_the_files(files: list[str], windows: bool, folder: str):
    command = "cargo check --all-targets --message-format=json"
    assert CARGO.build_command(files, windows=windows) == folder + command


def test_cargo_does_not_run_after_edits():
    """It runs the project's build scripts: only the tool that asks first may."""
    env = LocalExecutionEnvironment()
    after_edit = DiagnosticsConfig(rust_only=True, max_servers_per_language=1)
    assert DiagnosticsManager(env, after_edit).get_servers_for_file("lib.rs") == []
    assert DiagnosticsManager(env).get_servers_for_file("lib.rs") == [CARGO]
