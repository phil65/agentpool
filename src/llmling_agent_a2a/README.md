# llmling-agent A2A Integration

A2A (Agent2Agent) integration for llmling-agent, enabling seamless interoperability with BeeAI framework v0.3.x+ and other A2A-compatible systems.

## Overview

This package provides a bridge between llmling-agent's powerful agent system and the A2A protocol, allowing you to:

- Expose llmling agents as A2A-compatible services
- Support streaming and non-streaming responses
- Handle session management and conversation history
- Enable agent-to-agent communication via A2A
- Implement routing, handoff, and orchestration patterns
- Integrate with BeeAI framework extensions (trajectory, citations, LLM services)

## Installation

```bash
# Install with A2A support
pip install llmling-agent[a2a]

# Or install BeeAI SDK separately
pip install beeai-sdk
```

## Quick Start

### Basic Agent Server

```python
from llmling_agent import Agent
from llmling_agent_a2a import A2AServer

# Create A2A server
server = A2AServer(port=8000)

# Register an agent
@server.agent(
    name="Chat Assistant",
    default_input_modes=["text", "text/plain"],
    default_output_modes=["text", "text/plain"],
    detail={
        "interaction_mode": "multi-turn",
        "user_greeting": "Hi! I'm your AI assistant. How can I help?",
        "version": "1.0.0"
    },
    skills=[{
        "id": "chat",
        "name": "Chat",
        "description": "General conversation and assistance",
        "tags": ["Chat", "Assistant"],
        "examples": ["Hello!", "How can you help me?"]
    }]
)
def create_chat_agent():
    return Agent(
        name="assistant",
        model="openrouter:openai/gpt-4o-mini",
        system_prompt="You are a helpful AI assistant."
    )

# Run the server
server.run()
```

### Loading from Config File

Use existing llmling-agent configuration files:

```python
from llmling_agent_a2a import A2AServer

# Load from existing agent config
server = await A2AServer.from_config("agents.yml")

# With custom server settings
server = await A2AServer.from_config(
    "agents.yml",
    host="0.0.0.0",
    port=8080
)

# All agents and teams from config are automatically registered
server.run()
```

#### Example Config File

```yaml
# Standard llmling-agent configuration
agents:
  chat_agent:
    name: "ChatAssistant"
    model: "gpt-4o-mini"
    system_prompt: "You are helpful"
    description: "A friendly AI assistant"

  translator:
    name: "Translator" 
    model: "gpt-4o-mini"
    system_prompt: "You translate text"
    description: "Expert translator"
    tools: ["translation_tools"]

teams:
  pipeline:
    mode: "sequential"
    members: ["chat_agent", "translator"]
    description: "Sequential processing pipeline"
```

A2A-specific settings are controlled via CLI parameters:

```bash
# Enable streaming for all agents
llmling-agent a2a agents.yml --streaming

# Disable streaming, custom host/port
llmling-agent a2a agents.yml --no-streaming --host 0.0.0.0 --port 8080

# Disable session management
llmling-agent a2a agents.yml --no-session-management
```

### CLI Usage

```bash
# Run agents from config as A2A server
llmling-agent a2a agents.yml

# Custom port and host
llmling-agent a2a agents.yml --port 8080 --host 0.0.0.0

# Test with curl (A2A format)
curl -X POST http://localhost:8000/agents/chat_agent/run \
     -H 'Content-Type: application/json' \
     -d '{"message":{"parts":[{"root":{"kind":"text","text":"Hello!"}}]}}'
```

## A2A Protocol Features

### Message Format

A2A uses a simplified message structure:

```python
# Input message
{
    "message": {
        "parts": [
            {"root": {"kind": "text", "text": "Hello!"}},
            {"root": {"kind": "file", "name": "doc.pdf", "content": "..."}}
        ]
    }
}

# Response
{
    "text": "Hello! How can I help you?",
    "metadata": {...}
}
```

### Extensions Support

A2A agents automatically receive extension services:

```python
@server.agent(name="advanced_agent")
async def advanced_agent(
    message: Message,
    context: RunContext,
    trajectory: Annotated[TrajectoryExtensionServer, TrajectoryExtensionSpec()],
    citation: Annotated[CitationExtensionServer, CitationExtensionSpec()],
    llm_ext: Annotated[LLMServiceExtensionServer, LLMServiceExtensionSpec.single_demand()],
):
    # Show progress
    yield trajectory.trajectory_metadata(
        title="Processing",
        content="Analyzing your request..."
    )
    
    # Use managed LLM service
    if llm_ext:
        llm_config = llm_ext.data.llm_fulfillments.get("default")
        # Use llm_config for model access
    
    # Add citations
    yield citation.citation_metadata(citations=[{
        "url": "https://example.com",
        "title": "Source",
        "description": "Referenced source",
        "start_index": 0,
        "end_index": 100
    }])
    
    yield AgentMessage(text="Here's my response with sources!")
```

## Patterns

### 1. Routing Pattern

Route requests to specialized agents based on content:

```python
server = A2AServer()

@server.agent(name="spanish_translator")
def spanish_agent():
    return Agent(
        name="spanish_expert",
        system_prompt="Translate to Spanish accurately."
    )

@server.agent(name="french_translator")
def french_agent():
    return Agent(
        name="french_expert", 
        system_prompt="Translate to French accurately."
    )

@server.agent(name="router")
def router_agent():
    async def translate_spanish(text: str) -> str:
        agent = server.get_agent("spanish_translator")
        result = await agent.run(f"Translate: {text}")
        return str(result.content)
    
    async def translate_french(text: str) -> str:
        agent = server.get_agent("french_translator")
        result = await agent.run(f"Translate: {text}")
        return str(result.content)
    
    return Agent(
        name="translation_router",
        system_prompt="Route translation requests to the right expert.",
        tools=[translate_spanish, translate_french]
    )
```

### 2. File Processing

A2A supports file uploads in message parts:

```python
@server.agent(
    name="file_processor",
    default_input_modes=["text", "application/pdf", "text/csv", "application/json"]
)
async def file_processor_agent(
    message: Message,
    context: RunContext,
    trajectory: TrajectoryExtensionServer,
):
    from llmling_agent_a2a.converters import extract_file_content
    from beeai_sdk.util.file import load_file
    
    # Extract text and files
    text_content = ""
    files = extract_file_content(message)
    
    for part in message.parts:
        if part.root.kind == "text":
            text_content = part.root.text
        elif part.root.kind == "file":
            yield trajectory.trajectory_metadata(
                title="Processing File",
                content=f"Analyzing {part.root.name}..."
            )
            
            async with load_file(part.root) as file_content:
                # Process file content
                content = file_content.text
                # Analyze with your agent...
    
    yield AgentMessage(text=f"Processed {len(files)} files: {text_content}")
```

### 3. Team Orchestration

Use llmling-agent's powerful team system:

```python
# Register individual agents
@server.agent(name="analyzer")
def analyzer():
    return Agent(name="analyzer", system_prompt="Analyze content.")

@server.agent(name="summarizer") 
def summarizer():
    return Agent(name="summarizer", system_prompt="Create summaries.")

# Register team orchestrator
@server.team(
    name="processing_pipeline", 
    orchestration_mode="sequential",
    skills=[{
        "id": "pipeline",
        "name": "Processing Pipeline",
        "description": "Sequential content processing",
        "tags": ["Analysis", "Pipeline"],
        "examples": ["Analyze and summarize this document"]
    }]
)
def processing_team():
    analyzer = server.get_agent("analyzer")
    summarizer = server.get_agent("summarizer")
    
    # Create sequential pipeline
    return analyzer | summarizer
```

## Migration from ACP

If migrating from the old ACP integration:

### Dependencies
```bash
# Old
pip install acp-sdk

# New
pip install beeai-sdk
```

### Imports
```python
# Old
from acp_sdk import Message
from acp_sdk.server import Context, Server
from llmling_agent_acp import ACPServer

# New
from a2a.types import Message
from beeai_sdk.server.context import RunContext
from beeai_sdk.server import Server
from llmling_agent_a2a import A2AServer
```

### Function Signatures
```python
# Old ACP
async def agent_function(input: list[Message], context: Context):
    yield MessagePart(content="Hello")

# New A2A
async def agent_function(
    message: Message, 
    context: RunContext,
    trajectory: TrajectoryExtensionServer = None,
    citation: CitationExtensionServer = None,
    llm_ext: LLMServiceExtensionServer = None,
):
    yield AgentMessage(text="Hello")
```

### Agent Registration
```python
# Old ACP
@server.agent(
    name="agent",
    metadata=Metadata(...)
)

# New A2A
@server.agent(
    name="agent",
    default_input_modes=["text", "text/plain"],
    default_output_modes=["text", "text/plain"],
    detail=AgentDetail(...),
    skills=[AgentSkill(...)]
)
```

## Examples

See `examples.py` for complete implementations of:

- **Chat Agent**: Simple conversational agent with A2A extensions
- **Translation Router**: Route to language-specific agents  
- **File Processor**: Handle document uploads and analysis
- **Team Pipeline**: Sequential processing with trajectory tracking
- **Structured Analysis**: Typed response format with citations

## Integration with BeeAI

The A2A server is fully compatible with BeeAI framework v0.3.x+:

```python
# BeeAI client usage
from beeai_sdk.client import Client

async with Client(base_url="http://localhost:8000") as client:
    response = await client.run_agent(
        agent="chat_agent",
        message=Message(parts=[
            MessagePart(root=TextPart(kind="text", text="Hello!"))
        ])
    )
    print(response.text)
```

## API Compatibility

Supports all A2A protocol features:

- Agent registration and discovery with skills
- Multi-modal input/output support
- Extension services (trajectory, citations, LLM)
- Session management and context
- File upload and processing
- Message routing and handoff
- Team orchestration

## Advanced Usage

### Custom Extensions

Integrate with custom BeeAI extensions:

```python
@server.agent(name="custom_agent")
async def custom_agent(
    message: Message,
    context: RunContext,
    custom_ext: Annotated[CustomExtensionServer, CustomExtensionSpec()],
):
    # Use custom extension
    result = await custom_ext.do_something()
    yield AgentMessage(text=f"Custom result: {result}")
```

### Memory and Context

A2A provides improved context management:

```python
def get_memory(context: RunContext) -> UnconstrainedMemory:
    context_id = getattr(context, "context_id", 
                        getattr(context, "session_id", "default"))
    return memories.setdefault(context_id, UnconstrainedMemory())
```

## License

Same as llmling-agent main project.