# /// script
# dependencies = ["agentpool"]
# ///


"""Example of AI-human interaction: the agent asks the user when unsure.

This example demonstrates:
- Giving an agent the `question` tool
- The agent asking the user instead of guessing
- The pool's input provider collecting the answer (the console here)
"""

import asyncio
import os
from pathlib import Path

from agentpool import AgentPool, AgentsManifest


# set your OpenAI API key here
os.environ["OPENAI_API_KEY"] = os.environ.get("OPENAI_API_KEY", "your_api_key_here")


QUESTION = """
What is the current status of Project DoomsDay?
This is crucial information that only a human would know.
If you don't know, ask me.
"""


async def run_example() -> None:
    # Load config from YAML
    config_path = Path(__file__).parent / "config.yml"
    manifest = AgentsManifest.from_file(config_path)

    async with AgentPool(manifest) as pool:
        # Get the assistant agent
        assistant = pool.get_agent("assistant")

        # Run interaction
        await assistant.run(QUESTION)

        # Print conversation history
        print(await assistant.conversation.format_history())


if __name__ == "__main__":
    asyncio.run(run_example())
