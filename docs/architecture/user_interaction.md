# User Interaction Architecture

## Core Abstraction

AgentPool uses **InputProvider** to handle user interactions across different execution contexts (CLI, ACP, OpenCode, tests).

### Three-Layer Architecture

```
┌─────────────────────────────────────────────┐
│ Layer 1: Tools (Protocol-Agnostic)         │
│ - question, tool confirmations              │
│ - Only knows MCP types                      │
│ - Calls ctx.handle_elicitation()            │
└─────────────────────────────────────────────┘
              ↓
┌─────────────────────────────────────────────┐
│ Layer 2: Context (Router)                   │
│ - get_input_provider()                      │
│ - Resolution: context → pool → fallback     │
│ - Pure delegation, no protocol logic        │
└─────────────────────────────────────────────┘
              ↓
┌─────────────────────────────────────────────┐
│ Layer 3: InputProvider (Protocol-Specific)  │
│ ┌──────┐ ┌─────┐ ┌──────────┐ ┌──────┐     │
│ │Stdlib│ │ ACP │ │ OpenCode │ │ Mock │     │
│ └──────┘ └─────┘ └──────────┘ └──────┘     │
└─────────────────────────────────────────────┘
```

**Why separate layers**: Different contexts have fundamentally different I/O mechanisms (blocking stdin vs SSE+HTTP vs protocol RPCs). Unifying them would violate their native patterns.

## Providers

### StdlibInputProvider
**Location**: `agentpool/ui/stdlib_provider.py`  
**Usage**: CLI, fallback  
**Mechanism**: Terminal prompts; elicitation forms through promptantic (validated against the schema)  
**Limitations**: No custom answers (closed option lists)

### ACPInputProvider
**Location**: `agentpool_server/acp_server/input_provider.py`  
**Usage**: ACP v2 clients (Zed, acptui, ...)  
**Mechanism**: Forwards elicitations as ACP v2 `elicitation/create` (form / URL mode) when
the client announces the capability. Otherwise booleans and enums (`enum` or titled `oneOf`,
up to 3 options) become permission options, other forms accept/decline.

### OpenCode V2 InputProvider
**Location**: `agentpool_server/opencode_v2_server/interactions.py`  
**Usage**: OpenCode V2 TUI/Desktop/Web  
**Mechanism**: SSE events (`permission.asked` / `form.created`) + HTTP reply endpoints  
**Flow**: Emit form/permission event → await HTTP reply → resolve future  
**Advantages**: Native forms & permissions, multi-select, unlimited options, rich descriptions

### MockInputProvider
**Location**: `agentpool/ui/mock_provider.py`  
**Usage**: Tests  
**Mechanism**: Pre-programmed responses

## Questions and custom answers

The `question` tool (`tools: - type: question`) asks one or more questions in the shape of
OpenCode's question tool and Claude Code's AskUserQuestion: each has a `question`, a short
`header`, `options` (`label` + `description`) and `multiple` for multi-select. They go out
as **one MCP form elicitation**, one property per question (`q0`, `q1`, ...):

```json
{
  "type": "object",
  "properties": {
    "q0": {
      "type": "string",
      "title": "Database",
      "description": "Which database should I use?",
      "oneOf": [
        {"const": "Postgres", "title": "Postgres", "description": "Relational, the default"},
        {"const": "SQLite", "title": "SQLite"}
      ],
      "_meta": {"agentpool/allowCustom": true}
    }
  },
  "required": ["q0"]
}
```

MCP and ACP elicitation enums are closed lists. The one thing they lack for questions is
"pick an option **or type your own answer**". agentpool adds it with one flag:
`"agentpool/allowCustom": true` in the `_meta` of an enum property (single-select `enum` /
`oneOf`, multi-select `array` of `enum` / `anyOf`). The question tool sets it by default
(`allow_custom: false` in the tool config turns it off).

**Why `_meta` on the property**: ACP v2 gives every elicitation property schema a `_meta`
extension point and forbids custom keys at the root of spec types. MCP (2026-07-28) defines
no extension slot on its primitive schemas, but `agentpool/allowCustom` follows MCP's
`_meta` key naming rules and JSON schema validators ignore unknown keywords, so the schema
stays valid for every client.

**Graceful degradation**: clients that know the flag offer a text input besides the
options and send the typed text as the value (for multi-select: as extra items). Clients
that don't know it show the closed list. agentpool never rejects a custom answer of a
flagged property; without the flag, an answer outside the list is invalid (the OpenCode
server answers the reply with 400 and keeps the form open).

Where the flag comes from and goes:

| Side | What happens |
|------|--------------|
| `question` tool | sets the flag on every choice (default) |
| Claude Code agent | its AskUserQuestion goes out as the question tool's form (`multiSelect` → multi-select), always flagged (Claude Code offers "Other"); the answers go back as Claude Code's `answers` (question text → answer, multi-select joined with ", ") |
| T3 / OpenCode V2 agents | their own "custom answer allowed" (`allowCustomAnswer`, `custom`) becomes the flag |
| `serve-opencode` | flagged choices become form fields with `custom: true`; a form of only such choices is an OpenCode question (`metadata.kind: "question"`, title "Questions", linked to the tool call), anything else an `mcp-elicitation` form |
| `serve-acp` | the schema goes out unchanged (`_meta` included); without client elicitation support, single-select questions become permission options (no custom answer) |
| stdlib (CLI) | promptantic shows the closed list |

## OpenCode Flow (Detailed)

```
Tool: question(questions=[{question, header, options, multiple}])
  ↓
Context: ctx.handle_elicitation(ElicitRequestFormParams)
  ↓
Provider: SessionInputProvider.get_elicitation()
  │
  ├─ One form field per property: title → header, description → question,
  │  options (label + description), multiselect, custom ← agentpool/allowCustom
  ├─ FormRegistry.create(): asyncio.Future, publish SSE `form.created`
  └─ await future  # Blocks until HTTP reply
  ↓
OpenCode UI receives SSE → shows the question picker
  ↓
User picks "Postgres" or types "MariaDB"
  ↓
POST /api/session/{id}/form/{formID}/reply {"answer": {"q0": "MariaDB"}}
  ↓
Validated against the fields (closed lists reject other values: 400)
  ↓
future.set_result(answer)  →  ElicitResult(action="accept", content={"q0": "MariaDB"})
  ↓
Tool tells the model: "Which database should I use?"="MariaDB"
```

Dismissing the form (`DELETE .../form/{formID}`) is `cancel`.

**Key insight**: SSE broadcasts the question, HTTP receives the response. The future bridges the async gap.

## Provider Resolution

```python
context.input_provider          # 1. Explicit (servers set per-session)
  ↓ (if None)
context.pool._input_provider    # 2. Pool default
  ↓ (if None)
StdlibInputProvider()           # 3. Fallback
```

## Current Issues

### 1. Ownership Ambiguity
**Problem**: Can be set on agent, pool, or context with unclear precedence  
**Fix**: Context should **always** own it, resolve at creation time

### 2. Invisible to Observers
**Problem**: Input requests don't appear in event stream  
**Impact**: Can't observe when agent waits, can't replay conversations  
**Fix**: Emit `InputRequestEvent` and `InputResolvedEvent` while still using provider for response

### 3. ACP Fallback Without Elicitation
**Problem**: Clients without ACP v2 elicitation support get questions as permission requests
(at most 3 options, no multi-select, no custom answer)

## Recommended Evolution

### Phase 1: Fix Ownership
```python
class NodeContext:
    input_provider: InputProvider  # Always set, never None
    
    @classmethod
    def create(cls, node, pool=None, input_provider=None):
        provider = input_provider or pool?._input_provider or StdlibInputProvider()
        return cls(node=node, input_provider=provider)
```

**Benefit**: Clear ownership, no scattered fallback logic

### Phase 2: Add Observability
```python
class InputProvider:
    event_emitter: EventEmitter | None
    
    async def get_elicitation(self, params):
        # Emit for observability
        if self.event_emitter:
            await self.event_emitter.emit(InputRequestEvent.from_params(params))
        
        # Handle via protocol-specific method
        result = await self._handle_elicitation(params)
        
        # Emit resolution
        if self.event_emitter:
            await self.event_emitter.emit(InputResolvedEvent(result))
        
        return result
```

**Benefit**: Input requests visible in stream, no breaking changes

### Phase 3: Bidirectional Streams (Future)
Support optional stream-based resume for advanced providers while keeping async fallback.

## Design Decision: Why Not Pure Event Stream?

**Considered**: Making all interactions part of the bidirectional event stream  
**Rejected because**:
- Different contexts are too different (blocking vs async vs protocol-specific)
- Adds bidirectional complexity to all clients
- Event stream becomes harder to reason about
- Current providers work well for their contexts

**Hybrid approach**: Emit events for observability, use providers for response handling

## Capability Matrix

ACP: with client elicitation support (without it: permission fallback).

| Feature | Stdlib | ACP | OpenCode | Mock |
|---------|--------|-----|----------|------|
| Text input | ✅ | ✅ | ✅ | ✅ |
| Tool confirm | ✅ | ✅ | ✅ | ✅ |
| Boolean | ✅ | ✅ | ✅ | ✅ |
| Single-select | ✅ | ✅ (fallback ≤3) | ✅ | ✅ |
| Multi-select | ✅ | ✅ (fallback ❌) | ✅ | ✅ |
| Descriptions | ✅ | ✅ | ✅ | ✅ |
| Custom answer (`agentpool/allowCustom`) | ❌ (closed list) | passed on, client-dependent | ✅ | ✅ |
| Async | ❌ | ✅ | ✅ | ✅ |

## Best Practices

**Tools**: Use MCP types, call `ctx.handle_elicitation()`, never check provider type  
**Servers**: Create provider per-session, inject via context  
**Tests**: Use MockProvider with pre-programmed responses  
**Agents**: Set at pool level unless run-specific override needed
