---
title: Commands
description: Slash commands for agent interaction
icon: material/console
---

# Commands

AgentPool provides a consistent command system across both CLI and web interfaces. Commands are prefixed with `/` and can take arguments and options.

## Essential Commands

### Session Management

```bash
/exit
```

Exit the current chat session cleanly.

### Tool Management

```bash
# List available tools
/list-tools

# Enable/disable specific tools
/enable-tool <name>
/disable-tool <name>

# Show detailed tool information
/show-tool <name>

# Register new tools
/register-tool <import_path> [--name custom_name] [--description "Tool description"]
Example: /register-tool json.dumps --name format_json --description "Format JSON data"

# Register a tool from Python code
/register-code-tool <code> [--name custom_name] [--description "Tool description"]
```

### Resource Management

```bash
# List available resources
/list-resources

# Show a resource and its files
/show-resource <name>
Example: /show-resource docs

# Add files of a resource to the next message
/add-resource <name>[/<path or pattern>]
Example: /add-resource docs/guide.md
Example: /add-resource docs/*.md
```

### Agent Configuration

```bash
# Show current agent configuration
/show-agent

# List available agents
/list-agents

# Change model
/set-model <model>
Example: /set-model gpt-5
```

## Additional Commands

### History

```bash
# Clear chat history
/clear

# Reset session state
/reset

# Search conversation history
/search-history [query] [--hours N] [--limit N]
```

Usage statistics are on the command line: `agentpool history stats`.

### Utility Commands

```bash
# Copy last assistant message
/copy-clipboard

# Open agent configuration file
/open-agent-file

# Show help
/help [command]
```

## Command Categories

### Core Operations

- `/help` - Show available commands or help for specific command
- `/exit` - Exit chat session
- `/clear` - Clear the chat history of the current session, stored messages included
- `/reset` - Clear the chat history like `/clear` and reset the tools

### Tool Management

- `/list-tools` - List available tools
- `/enable-tool` - Enable a tool
- `/disable-tool` - Disable a tool
- `/show-tool` - Show tool details
- `/register-tool` - Register new tool
- `/register-code-tool` - Register a tool from Python code

### Resource Management

- `/list-resources` - List available resources
- `/show-resource` - Show a resource and its files
- `/add-resource` - Add files of a resource to the next message

### Agent Management

- `/show-agent` - Show current configuration
- `/list-agents` - List available agents
- `/set-model` - Change model

### History

- `/search-history` - Search conversation history

### Utilities

- `/copy-clipboard` - Copy last response
- `/open-agent-file` - Open config file

## Command Line Conventions

- Commands start with forward slash (`/`)
- Arguments can be positional or named:

  ```bash
  /command arg1 arg2              # Positional
  /command --name value           # Named
  /command arg --name "value"     # Mixed
  ```

- Arguments with spaces must be quoted
- Options are prefixed with `--`

## Command Output

Commands provide feedback in different ways:

- Direct responses (success/failure messages)
- Formatted data (tables, JSON, YAML)
- System messages in chat
- Status updates

> **Note**: Some commands may be restricted based on agent capabilities and role configuration.
