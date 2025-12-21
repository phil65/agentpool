# A2A Agent Integration Design

## Overview

Add `A2AAgent` to AgentPool - a client for connecting to remote A2A (Agent-to-Agent) protocol agents. This follows the same pattern as `ACPAgent` and `AGUIAgent`.

## Goals

- Connect to any A2A-compatible agent via URL
- Stream events with full mapping to AgentPool's event system
- Support generic output types (`A2AAgent[TDeps, TResult]`)
- Handle `input_required` state transparently via InputProvider
- Maintain conversation continuity via shared `context_id`

## Non-Goals (Future Work)

- A2A server (exposing AgentPool agents via A2A protocol)
- Push notifications
- Multiple transports (gRPC, REST) - JSON-RPC only for now
- Authentication schemes beyond httpx client configuration

## Architecture

### File Structure

```
src/agentpool/agents/a2a_agent/
├── __init__.py           # Exports A2AAgent
├── a2a_agent.py          # Main A2AAgent class
└── a2a_converters.py     # Event/message conversion utilities

src/agentpool/models/
└── a2a_config.py         # A2AAgentConfig model
```

### Class Hierarchy

```python
class A2AAgent[TDeps, TResult](BaseAgent[TDeps, TResult]):
    """Client for remote A2A protocol agents."""
```

### Dependencies

Add to `pyproject.toml`:

```toml
[project.optional-dependencies]
a2a = ["a2a-python>=0.2.0"]
```

## Detailed Design

### 1. Configuration (`src/agentpool/models/a2a_config.py`)

```python
from pydantic import BaseModel

class A2AAgentConfig(BaseModel):
    """Configuration for A2A agent connection."""
    
    url: str
    """URL of the A2A agent (will fetch AgentCard from .well-known/)."""
    
    name: str | None = None
    """Override agent name (defaults to AgentCard.name)."""
    
    description: str | None = None
    """Override description (defaults to AgentCard.description)."""
    
    timeout: float = 300.0
    """Request timeout in seconds."""
```

### 2. Main Agent Class (`src/agentpool/agents/a2a_agent/a2a_agent.py`)

```python
class A2AAgent[TDeps, TResult](BaseAgent[TDeps, TResult]):
    """Client for remote A2A protocol agents."""
    
    def __init__(
        self,
        url: str | None = None,
        *,
        config: A2AAgentConfig | None = None,
        agent_card: AgentCard | None = None,
        name: str | None = None,
        description: str | None = None,
        output_type: type[TResult] = str,
        deps_type: type[TDeps] | None = None,
        input_provider: InputProvider | None = None,
        tool_confirmation_mode: ToolConfirmationMode = "never",
        event_handlers: Sequence[EventHandler] | None = None,
        httpx_client: httpx.AsyncClient | None = None,
        timeout: float = 300.0,
    ):
        ...
```

**Key attributes:**

- `_url: str` - Agent URL
- `_agent_card: AgentCard | None` - Cached agent card
- `_client: Client | None` - A2A SDK client (created on `__aenter__`)
- `_context_id: str` - Shared conversation context (UUID)
- `_output_type: type[TResult]` - For structured output deserialization

**Properties:**

- `name` - From config override or AgentCard
- `description` - From config override or AgentCard  
- `model_name` - Returns AgentCard info or "a2a"
- `context_id` - The conversation context ID

**Methods:**

- `reset_context()` - Start new conversation (new context_id)
- `run_stream(*prompts)` - Core streaming execution
- `run(*prompts)` - Accumulates stream, returns final ChatMessage

### 3. Execution Flow

```python
async def run_stream(
    self,
    *prompts: str | ChatMessage[Any],
) -> AsyncIterator[RichAgentStreamEvent[TResult]]:
    """Execute A2A agent with streaming."""
    
    message = self._build_a2a_message(prompts)
    task_id: str | None = None
    task: Task | None = None
    
    yield RunStartedEvent(
        thread_id=self._context_id,
        run_id=str(uuid4()),
        agent_name=self.name,
    )
    
    while True:
        config = MessageSendConfiguration(task_id=task_id) if task_id else None
        
        async for event in self._client.send_message(message, configuration=config):
            task, update = event
            task_id = task.id
            
            converted = convert_a2a_event(update or task, self.name, task_id, self._context_id)
            if converted:
                yield converted
        
        # Check for input_required - loop back with user input
        if task and task.status.state == TaskState.input_required:
            user_input = await self._handle_input_required(task)
            message = create_text_message_object(role=Role.user, content=user_input)
            continue
        
        break
    
    # Emit final message
    if task:
        final_message = self._build_final_message(task)
        yield StreamCompleteEvent(message=final_message)
```

### 4. Input Required Handling

```python
async def _handle_input_required(self, task: Task) -> str:
    """Handle A2A input_required state via InputProvider."""
    
    if not self._input_provider:
        raise A2AInputRequiredError(
            f"Agent requires input but no InputProvider configured. "
            f"Task: {task.id}, Message: {task.status.message}"
        )
    
    prompt = task.status.message or "Agent requires additional input"
    
    response = await self._input_provider.get_input(
        prompt=prompt,
        context={"task_id": task.id, "context_id": task.context_id},
    )
    
    return response
```

### 5. Event Conversion (`src/agentpool/agents/a2a_agent/a2a_converters.py`)

**A2A to AgentPool event mapping:**

| A2A Event | Condition | AgentPool Event |
|-----------|-----------|-----------------|
| `Task` | Initial | `RunStartedEvent` |
| `TaskStatusUpdateEvent` | `state=working` | `ToolCallProgressEvent(status="in_progress")` |
| `TaskStatusUpdateEvent` | `state=failed` | `RunErrorEvent` |
| `TaskStatusUpdateEvent` | `state=input_required` | *(triggers InputProvider)* |
| `TaskArtifactUpdateEvent` | Any | `ToolCallProgressEvent` with content items |
| `Message` | Final | `StreamCompleteEvent` |

**Part to ContentItem mapping:**

| A2A Part | AgentPool ContentItem |
|----------|----------------------|
| `TextPart` | `TextContentItem` |
| `FilePart` | `FileContentItem` |
| `DataPart` | `TextContentItem` (JSON serialized) |

**Message to ChatMessage conversion:**

```python
def convert_a2a_message[TResult](
    message: a2a.Message,
    output_type: type[TResult],
    context_id: str,
) -> ChatMessage[TResult]:
    """Convert A2A Message to AgentPool ChatMessage."""
    
    if output_type is str:
        content = extract_text_content(message.parts)
    else:
        content = extract_structured_content(message.parts, output_type)
    
    return ChatMessage(
        content=content,
        role="assistant",
        message_id=message.message_id,
        conversation_id=context_id,
    )
```

### 6. Structured Output Support

A2A supports structured data via `DataPart`. For `A2AAgent[TDeps, MyModel]`:

- **Sending**: Serialize `BaseModel` to `DataPart.data`
- **Receiving**: Find `DataPart` in response, deserialize to `output_type`

```python
def extract_structured_content[T](parts: list[Part], output_type: type[T]) -> T:
    """Extract and deserialize structured content from A2A parts."""
    for part in parts:
        if isinstance(part.root, DataPart):
            return output_type.model_validate(part.root.data)
    
    # Fallback: try to parse text as JSON
    text = extract_text_content(parts)
    return output_type.model_validate_json(text)
```

### 7. Lifecycle Management

```python
async def __aenter__(self) -> Self:
    """Initialize A2A client connection."""
    if self._agent_card is None:
        resolver = A2ACardResolver(httpx_client=self._httpx_client)
        self._agent_card = await resolver.get_agent_card(self._url)
    
    self._client = await ClientFactory.connect(
        self._url,
        client_config=ClientConfig(streaming=True),
    )
    
    return self

async def __aexit__(self, *args) -> None:
    """Clean up client resources."""
    if self._owns_httpx_client and self._httpx_client:
        await self._httpx_client.aclose()
```

### 8. Context Management

```python
# Conversation continuity via context_id
self._context_id: str = str(uuid4())

def reset_context(self) -> None:
    """Start a new conversation context."""
    self._context_id = str(uuid4())

# Each run() creates a new Task but shares context_id
# A2A server maintains history per context_id
```

## Usage Examples

### Basic Usage

```python
async with A2AAgent(url="https://example.com/agent") as agent:
    response = await agent.run("Hello, what can you do?")
    print(response.content)
```

### Streaming

```python
async with A2AAgent(url="https://example.com/agent") as agent:
    async for event in agent.run_stream("Analyze this data"):
        match event:
            case ToolCallProgressEvent(title=title):
                print(f"Progress: {title}")
            case StreamCompleteEvent(message=msg):
                print(f"Result: {msg.content}")
```

### Structured Output

```python
class AnalysisResult(BaseModel):
    summary: str
    confidence: float
    tags: list[str]

async with A2AAgent[None, AnalysisResult](
    url="https://example.com/agent",
    output_type=AnalysisResult,
) as agent:
    result = await agent.run("Analyze the market trends")
    print(result.content.summary)  # Typed as AnalysisResult
```

### With Input Provider

```python
async def my_input_provider(prompt: str, context: dict) -> str:
    return input(f"{prompt}: ")

async with A2AAgent(
    url="https://example.com/agent",
    input_provider=my_input_provider,
) as agent:
    # If agent requests input, provider is called automatically
    response = await agent.run("Start interactive session")
```

### From Config

```python
config = A2AAgentConfig(
    url="https://example.com/agent",
    name="MyAgent",
    timeout=60.0,
)

async with A2AAgent(config=config) as agent:
    response = await agent.run("Hello")
```

## Implementation Tasks

1. **Create config model** (`src/agentpool/models/a2a_config.py`)
   - `A2AAgentConfig` with url, name, description, timeout

2. **Create converters** (`src/agentpool/agents/a2a_agent/a2a_converters.py`)
   - `convert_a2a_event()` - A2A event to AgentPool event
   - `convert_a2a_message()` - A2A Message to ChatMessage
   - `convert_artifact_parts()` - Parts to ContentItems
   - `extract_text_content()` - Extract text from parts
   - `extract_structured_content()` - Extract and deserialize DataPart

3. **Create main agent** (`src/agentpool/agents/a2a_agent/a2a_agent.py`)
   - `A2AAgent` class extending `BaseAgent`
   - Constructor with config/kwargs pattern
   - `run_stream()` implementation
   - `_handle_input_required()` 
   - `_build_a2a_message()`
   - `_build_final_message()`
   - Lifecycle methods (`__aenter__`, `__aexit__`)

4. **Create package init** (`src/agentpool/agents/a2a_agent/__init__.py`)
   - Export `A2AAgent`

5. **Update exports** (`src/agentpool/agents/__init__.py`)
   - Add `A2AAgent` to `__all__`

6. **Update models exports** (`src/agentpool/models/__init__.py`)
   - Add `A2AAgentConfig` to exports

7. **Add dependency** (`pyproject.toml`)
   - Add `a2a = ["a2a-python>=0.2.0"]` to optional dependencies

8. **Add tests** (`tests/agents/test_a2a_agent.py`)
   - Unit tests for converters
   - Integration tests with mock A2A server
   - Test input_required flow
   - Test structured output

## Open Questions

None - design is complete and approved.
