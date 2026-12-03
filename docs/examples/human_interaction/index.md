---
title: Human Interaction
description: AI-Human interaction patterns
icon: material/account
hide:
  - toc
---

# Human Interaction

/// mknodes
{{ ['docs/examples/human_interaction/main.py', 'docs/examples/human_interaction/config.yml'] | pydantic_playground }}
///


This example demonstrates how an agent can ask the user for information it doesn't have:

- Giving an agent the `question` tool
- Letting the agent decide when to ask instead of guessing
- Collecting the answer through the pool's input provider

## How It Works

1. The assistant gets the `question` tool (`tools: - type: question`).

2. When it meets a question it can't answer:
   - It calls the `question` tool with what it needs to know
   - The pool's input provider asks the user: on the console here, or in the client
     when the agent is served over ACP, AG-UI or OpenCode
   - It uses the answer in its reply

3. The conversation might look like this:

   ```text
   Assistant (question): What is the current status of Project DoomsDay?
   User: Project DoomsDay is currently in Phase 2, with 60% completion.
   Assistant: Project DoomsDay is in Phase 2 and is 60% complete.
   ```
