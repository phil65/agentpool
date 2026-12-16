# Idea: agentpool as the delegation machinery for coding agents

Status: idea, 2026-12-08 (owner: "agentpool should provide most, not the skill").
Not verified against the current code: check what exists before building
(`serve-mcp` background tasks, `src/agentpool_server/acp_server/DETACHED_SESSIONS.md` which
already implements detached ACP sessions, and `serve-mcp`'s `ask_<name>(prompt, session)`).

## Why

Claude Code delegates to other agents (Gemini through `agy acp`, later codex,
opencode) through two skills in `~/.agents/skills/`: `gemini-worker` (one-shot
`agy -p` reviews: every review starts from scratch) and `acp-worker` (a CLI on
aclientp with `run` / `continue` via ACP `session/load`, workers in a
hard-coded dict, briefs written by hand). What Claude Code's own subagents
have and these lack: named roles with fixed briefs and rights, background
runs with a wake-up, follow-ups in the same session, answering the worker's
questions and permission requests. On 2026-12-08 six reviews cost ~350k
Gemini tokens, a second full round among them where a follow-up in the same
session would have done. The machinery belongs in agentpool, the skill
should only say how to use it.

## The caller's constraints (Claude Code)

- Speaks MCP as a client, but a tool call blocks its turn (a 10-minute build
  or review would block it, with timeout risk).
- Waits only through a background shell command that ends: then it's woken.
- Gets no pushes (MCP notifications don't wake it).

So waiting has to be a command that returns when something happens.

## What agentpool would offer

1. **Start, non-blocking**: `start(role, prompt, cwd)` returns a task id at
   once; several tasks in parallel (ACP agents already serve several
   sessions).
2. **Wait for attention** (the central piece): `agentpool wait <id>` returns
   when the task is done, asks a question, or wants a permission. The caller
   runs it in the background and is woken exactly then.
3. **Answer**: `reply(id, text)` for questions; `decide(id, request,
   allow|deny)` for permission requests and elicitations, routed to the
   delegating agent (not the human); the role's policy says what is allowed
   alone and what goes up to the human. Today `--dangerously-skip-permissions`
   stands in for this.
4. **Read**: `status(id)` (running, waiting, done, failed); `events(id,
   since)` (messages, tool calls, files changed, condensed); the final report,
   structured where the role has a schema (a review: findings with file,
   line, severity, summary).
5. **Continue and cancel**: `reply` on a finished task is a follow-up in the
   same session ("check only the fixes in commit Y"); `cancel(id)`.
6. **Roles as configuration** (agentpool's YAML): agent and model, working
   folder (fresh worktree of origin/main, existing folder, read-only),
   sandbox, permission policy, brief template (threat model, non-goals, report
   format), output schema. `reviewer` and `builder` are two entries.
7. **Tokens per task** (input, output, thinking) in `status`, for budget rules
   and for answering "what did this cost".

## Architecture

A pending question or permission request must be held by a live ACP
connection: a small local daemon holds the sessions (`session/load` alone,
as `acp-worker` does, only resumes stopped sessions). Two front ends on one
task API: the CLI (for Claude Code: `start`, `wait`, `reply`, `decide`,
`status`, `events`, `cancel`) and MCP tools (for Contexter and other MCP
clients: the same as short, non-blocking calls; `wait` with a bounded
timeout).

## Smallest useful cut

1, 2, 3 (`reply` only), 4 and 6 with a `reviewer` and a `builder` role. Then
the skills shrink to "how to call it" plus the house rules (no review on
small increments, one review per change, fixes checked with a follow-up,
the budget table). Later: `decide` (permission routing), output schemas,
token accounting.
