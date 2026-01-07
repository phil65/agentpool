"""REPL worker subprocess - runs code and returns JSON results.

This script is spawned by REPLSession and communicates via stdin/stdout using JSON.

Protocol:
    Input:  {"code": "python code here"}
    Output: {"ok": true, "output": "...", "incomplete": false}
            {"ok": false, "error": "...", "traceback": "..."}
"""

from __future__ import annotations

import code
import io
import json
import sys
import traceback


class REPLWorker:
    """Worker that executes code and returns JSON results."""

    def __init__(self):
        self.interp = code.InteractiveInterpreter()

    def execute(self, source: str) -> dict:
        """Execute code and return result dict."""
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()

        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = stdout_capture
        sys.stderr = stderr_capture

        try:
            # Check if input is incomplete (unclosed block)
            try:
                compiled = code.compile_command(source, "<repl>", "single")
            except (SyntaxError, OverflowError, ValueError) as e:
                return {
                    "ok": False,
                    "error": f"{type(e).__name__}: {e}",
                    "output": "",
                    "incomplete": False,
                }

            if compiled is None:
                # Incomplete input
                return {
                    "ok": True,
                    "output": "",
                    "incomplete": True,
                }

            # Execute the compiled code
            self.interp.runcode(compiled)

            return {
                "ok": True,
                "output": stdout_capture.getvalue() + stderr_capture.getvalue(),
                "incomplete": False,
            }

        except SystemExit:
            # Don't let user code kill the worker
            return {
                "ok": False,
                "error": "SystemExit is not allowed in REPL",
                "output": stdout_capture.getvalue(),
                "incomplete": False,
            }
        except Exception:  # noqa: BLE001
            return {
                "ok": False,
                "error": str(sys.exc_info()[1]),
                "traceback": traceback.format_exc(),
                "output": stdout_capture.getvalue(),
                "incomplete": False,
            }
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr


def main():
    """Main loop - read JSON requests, execute, write JSON responses."""
    worker = REPLWorker()

    for line in sys.stdin:
        stripped = line.strip()
        if not stripped:
            continue

        try:
            request = json.loads(stripped)
        except json.JSONDecodeError:
            response = {"ok": False, "error": "Invalid JSON request"}
            print(json.dumps(response), flush=True)
            continue

        code_to_run = request.get("code", "")
        result = worker.execute(code_to_run)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
