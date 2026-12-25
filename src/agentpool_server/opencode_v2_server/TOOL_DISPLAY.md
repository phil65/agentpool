# Tool display for OpenCode clients

How AgentPool tool calls reach the OpenCode V2 clients (TUI, web, desktop) of the pinned
OpenCode version (2.6.0), so they use OpenCode's own renderers. Audit with the real client:
`~/dev/oss/reviews/2026-12-12-opencode-metadata.md` (in the owner's workspace).

## Where the data comes from

Tools don't return display metadata (`ToolResult` has none since 54748cbb6). They report what
they do through events while they run, and the V2 server derives OpenCode's tool part from them
(`src/agentpool_server/opencode_v2_server/run_converter.py`):

| Event | OpenCode tool part |
|---|---|
| tool name, arguments | `name` and `state.input`, renamed by `tool_display.py` (`bash` -> `shell`, `old_string` -> `oldString`, ...); the original name in `metadata.agentpoolTool` |
| `DiffContentItem` (`file_edit_progress`) | `metadata.files`: one `FileDiff` per file (`{file, patch, additions, deletions, status}`), first to latest content; the step's `snapshot.files`; a `filesystem.changed` event |
| `ProcessSignal` exit / kill | `metadata.exit`, `metadata.killed` |
| `PlanUpdateEvent` of the call | `metadata.todos`; for a tool not shown as `todowrite`, also an extra `todowrite` part after it |
| `StatsContentItem` (latest of the call) | `metadata.matches` (matching lines), `metadata.count` (files / entries), `metadata.truncated`: the grep and glob renderers show "(N matches)" |
| `AnswersContentItem` (question tool, Claude Code `AskUserQuestion`, OpenCode V2 agent's `question`) | `metadata.answers` (one list per question): the question renderer lists the answers ("# Questions") instead of "Asked N questions" |
| `ProgramCallsContentItem` (OpenCode V2 agent's `execute`; latest of the call) | `metadata.toolCalls` (`tool`, `status`, `input`, `metadata`): the execute renderer lists the calls its program made; the context breakdown sorts the call by them |
| text items, process output | `metadata.output` (the web client shows it while the call runs) |
| progress title | `metadata.title` (V2 has no title field; kept for other readers) |
| `TaskStartedEvent` / `SubAgentEvent` of the call | `metadata.sessionID`, `metadata.status` (`running`, then `completed`, `error` or `cancelled`; a background task's stays `running`) |
| tool result | `state.content` (text) |

Terminal tool events replace the running metadata (as in OpenCode), so the final event carries
all of it.

## Subagents: child sessions

Like OpenCode's `subagent` tool, every subagent run is a child session (`parentID` = the
calling session; `children.py`), so the TUI opens it from the call and the web lists it with
the session's subagents. The child gets the prompt as its user message, then the run's own
steps, text and tool calls as events of the child (`session.created` first, then
`session.execution.started` ... `succeeded` / `failed` / `interrupted`). A native subagent's
child session has the ID of its pool session (`TaskStartedEvent.session_id`), so a continued
task (`task(session_id=...)`) continues the same child. Nested runs are children of the
child. The child ends with its run, its task, the delegating call, or the parent's turn (a
cancelled turn interrupts it). A background task's run isn't streamed: its child shows the
task's result when it finishes. The job of a subagent task names the child
(`childSessionID`). While the call runs, `metadata.sessionID` only goes out with progress
events (ephemeral, as in OpenCode); the call's end persists it.

Permission requests (`interactions.py`) carry the tool arguments as metadata and, for edit and
write tools, the change as `files` (the edit applied to the current file), which the TUI's
permission prompt shows as a diff.

Their `action` is OpenCode's permission action (`tool_display.permission_action`), not the
agent's tool name: OpenCode's prompt picks its view by action, and its rules are keyed by it.

| Action | Prompt view (TUI) | AgentPool / Claude Code / Codex tools |
|---|---|---|
| `edit` | "Edit <path>" with the diff of `metadata.files[0]` | `edit`, `write`, `regex_replace_lines`, `Edit`, `Write`, `MultiEdit`, `NotebookEdit`, Codex `file_change` |
| `shell` | "Shell command" / `$ command` (from the call's input) | `bash`, `sandbox_bash`, `Bash`, Codex `command_execution` |
| `read`, `grep`, `glob` | "Read <path>", `Grep "pattern"`, `Glob "pattern"` | `read`, `list_directory`, `Read`, `LS`, `grep`, `Grep`, `Glob` |
| `webfetch`, `websearch` | URL / query | `WebFetch`, `WebSearch`, `web_search` |
| `skill`, `subagent`, `todowrite` | skill name, subagent, todos | `load_skill`, `Skill`, Codex `skill:<name>`; `task`, `Task`; `set_plan`, `TodoWrite` |
| anything else | "Call tool <name>" | the tool's own name |

As in OpenCode, write and edit share one rule ("always allow edit" covers both). Saved rules
from before 2026-12-12 were keyed by tool name (`bash`, `write`, `Bash`, ...) and no longer
match: the first call asks again.

## Renderers (OpenCode 2.6.0)

The TUI matches `shell, glob, read, grep, webfetch, websearch, write, edit, subagent, execute,
patch, todowrite, question, skill` (aliases `bash`, `task`, `apply_patch`); anything else gets
the generic line `name [arg=value, ...]`. The web client still renders `list` too, but folders are
shown as `read` (as OpenCode itself does since its list tool went in 2026-04).

| OpenCode renderer | Reads | AgentPool tools shown with it |
|---|---|---|
| `shell` | `input.command`, `input.workdir`; `metadata.shellID/status` (background shells, not supported) | `bash`, `sandbox_bash`, Claude Code `Bash`, Codex `bash` |
| `read` | `input.path/offset/limit`; `metadata.loaded` (`truncated` is sent, not shown) | `read`, `Read`; `list_directory`, `LS` (OpenCode reads folders with `read`: "→ Read work/") |
| `edit` | `input.path`; `metadata.files[0]` (diff), `metadata.diagnostics` | `edit` (also `edit_batch`), `regex_replace_lines`, `Edit` |
| `write` | `input.path`, `input.content`; `metadata.diagnostics` | `write`, `Write` |
| `grep` / `glob` | `input.pattern/path/include`; `metadata.matches` / `metadata.count` (0 is not shown) | `grep` (matches), `Grep` (matches in content and count mode; its default files mode has only a file count, which the grep renderer doesn't show), `Glob` (count) |
| `todowrite` | `input.todos` (`{content, status}`): checklist, TUI sidebar, web todo dock (the latest completed `todowrite`) | `set_plan` (`entries` -> `todos`), Claude Code `TodoWrite`. Other tools that change the plan (the step plan tools `add_plan_entry`, `update_plan_entry`, `remove_plan_entry`) keep their own line and are followed by a `todowrite` part (`<call id>-plan`) with the whole plan |
| `execute` | `metadata.toolCalls`, `metadata.files`, `metadata.error` (not sent) | OpenCode V2 agent's `execute`; `execute_code` (no calls listed) |
| `skill` | `metadata.name` or `input.id` | `load_skill`, `Skill` |
| `subagent` | `input.agent/description`; `metadata.sessionID` (child session link, click to open), `metadata.status` | `task`, `Task`, `Agent` |
| `webfetch` / `websearch` | `input.url` / `input.query`; `metadata.provider` | `WebFetch`, `WebSearch`, Codex `web_search` |

When OpenCode renames tools or changes what a renderer reads (see "Updating the OpenCode
version" in `AGENTS.md`), update `tool_display.py`, this table and
`tests/servers/opencode_v2_server/test_tool_metadata.py`.
