"""Example A2A server implementations showcasing different patterns."""

from __future__ import annotations

import asyncio
from typing import Annotated

from llmling_agent import Agent
from llmling_agent_a2a import A2AServer


# Example 1: Simple Chat Agent with A2A Extensions
def create_chat_example() -> A2AServer:
    """Create a simple chat agent example."""
    server = A2AServer(port=8001)

    @server.agent(
        name="Chat Assistant",
        default_input_modes=["text", "text/plain"],
        default_output_modes=["text", "text/plain"],
        detail={
            "interaction_mode": "multi-turn",
            "user_greeting": "Hi! I'm your AI assistant. How can I help you today?",
            "version": "1.0.0",
            "framework": "llmling-agent",
        },
        skills=[
            {
                "id": "chat",
                "name": "General Chat",
                "description": "Helpful AI assistant for general conversation and questions",
                "tags": ["Chat", "Assistant", "General"],
                "examples": [
                    "Hello! How are you?",
                    "Can you help me write an email?",
                    "What's the weather like?",
                    "Explain quantum computing in simple terms",
                ],
            }
        ],
    )
    async def create_chat_agent(
        message,
        context,
        trajectory: Annotated[
            TrajectoryExtensionServer, "TrajectoryExtensionSpec()"
        ] = None,
        citation: Annotated[CitationExtensionServer, "CitationExtensionSpec()"] = None,
        llm_ext: Annotated[
            LLMServiceExtensionServer, "LLMServiceExtensionSpec.single_demand()"
        ] = None,
    ):
        agent = Agent(
            name="chat_assistant",
            model="openrouter:openai/gpt-4o-mini",
            system_prompt=(
                "You are a helpful AI assistant. Be conversational, friendly, "
                "and provide accurate information. If you reference external sources, "
                "make sure to cite them appropriately."
            ),
            description="A friendly AI assistant for general conversation",
        )

        from llmling_agent_a2a.wrappers import A2AAgentWrapper

        wrapper = A2AAgentWrapper(agent, streaming=True)
        async for result in wrapper(message, context, trajectory, citation, llm_ext):
            yield result

    return server


# Example 2: File Processing Agent
def create_file_processing_example() -> A2AServer:
    """Create file processing agent example."""
    server = A2AServer(port=8002)

    @server.agent(
        name="File Processor",
        default_input_modes=[
            "text",
            "text/plain",
            "application/pdf",
            "text/csv",
            "application/json",
            "text/markdown",
        ],
        default_output_modes=["text", "text/plain"],
        detail={
            "interaction_mode": "multi-turn",
            "user_greeting": "Upload a file and I'll analyze it for you!",
            "version": "1.0.0",
            "tools": [
                {
                    "name": "PDF Analysis",
                    "description": "Extract and analyze content from PDF documents",
                },
                {
                    "name": "CSV Processing",
                    "description": "Analyze data patterns and generate insights from CSV files",
                },
                {
                    "name": "JSON Parsing",
                    "description": "Parse and analyze structured JSON data",
                },
            ],
        },
        skills=[
            {
                "id": "file_analysis",
                "name": "File Analysis",
                "description": "Analyze and extract insights from uploaded documents",
                "tags": ["Files", "Analysis", "Documents"],
                "examples": [
                    "Analyze this CSV file for trends",
                    "Summarize the main points in this PDF",
                    "What are the key fields in this JSON?",
                    "Extract data from this document",
                ],
            }
        ],
    )
    async def create_file_processor(
        message,
        context,
        trajectory=None,
        citation=None,
        llm_ext=None,
    ):
        from beeai_sdk.a2a.types import AgentMessage

        from llmling_agent_a2a.converters import extract_file_content, from_a2a_message

        if trajectory:
            yield trajectory.trajectory_metadata(
                title="File Analysis",
                content="Analyzing uploaded files and text content...",
            )

        # Extract text and files
        text_content = from_a2a_message(message)
        files = extract_file_content(message)

        if not files and not text_content.strip():
            yield AgentMessage(
                text="Please upload a file or provide some text to analyze."
            )
            return

        analysis_results = []

        # Process each file
        for file_info in files:
            if trajectory:
                yield trajectory.trajectory_metadata(
                    title=f"Processing {file_info['name']}",
                    content=f"Analyzing file: {file_info['name']} ({file_info.get('content_type', 'unknown type')})",
                )

            try:
                # In a real implementation, you'd use load_file here
                # async with load_file(file_part) as loaded_content:
                #     content = loaded_content.text

                # For this example, we'll use the mock content
                content = file_info.get("content", "")
                file_name = file_info["name"]

                if file_name.endswith(".csv"):
                    analysis = f"CSV Analysis for {file_name}:\n"
                    analysis += f"- File contains {len(content.split('\n'))} lines\n"
                    analysis += "- Detected columns and data patterns\n"
                    analysis += "- Key insights: [This would contain actual CSV analysis]"

                elif file_name.endswith(".pdf"):
                    analysis = f"PDF Analysis for {file_name}:\n"
                    analysis += f"- Document contains {len(content.split())} words\n"
                    analysis += (
                        "- Main topics: [This would contain actual PDF analysis]\n"
                    )
                    analysis += "- Key sections identified"

                elif file_name.endswith(".json"):
                    analysis = f"JSON Analysis for {file_name}:\n"
                    analysis += "- Structure: [This would contain actual JSON structure analysis]\n"
                    analysis += "- Key fields and data types identified\n"
                    analysis += f"- Data size: {len(content)} characters"

                else:
                    analysis = f"General Analysis for {file_name}:\n"
                    analysis += (
                        f"- Content type: {file_info.get('content_type', 'unknown')}\n"
                    )
                    analysis += f"- Size: {len(content)} characters\n"
                    analysis += "- Content preview: " + content[:200] + "..."

                analysis_results.append(analysis)

            except Exception as e:
                analysis_results.append(f"Error processing {file_info['name']}: {e}")

        # Combine with text analysis if provided
        if text_content.strip():
            analysis_results.append(
                f"Text Analysis:\n- Input text: {text_content[:100]}...\n"
                f"- Length: {len(text_content)} characters"
            )

        # Generate final response
        final_response = "File Processing Complete!\n\n" + "\n\n".join(analysis_results)

        if citation and files:
            # Add citations for processed files
            citations = []
            for _i, file_info in enumerate(files):
                citations.append({
                    "title": f"Processed File: {file_info['name']}",
                    "description": f"Analysis of uploaded file {file_info['name']}",
                    "start_index": 0,
                    "end_index": len(final_response),
                })

            yield citation.citation_metadata(citations=citations)

        yield AgentMessage(text=final_response)

    return server


# Example 3: Translation Router with Agent-to-Agent Communication
def create_routing_example() -> A2AServer:
    """Create translation routing example."""
    server = A2AServer(port=8003)

    # Specialized translation agents
    @server.agent(
        name="Spanish Translator",
        detail={
            "interaction_mode": "single-turn",
            "version": "1.0.0",
        },
        skills=[
            {
                "id": "spanish_translation",
                "name": "Spanish Translation",
                "description": "Expert Spanish translation service",
                "tags": ["Translation", "Spanish"],
                "examples": ["Translate this to Spanish: Hello world"],
            }
        ],
    )
    async def create_spanish_agent(message, context, **kwargs):
        agent = Agent(
            name="spanish_translator",
            model="openrouter:openai/gpt-4o-mini",
            system_prompt=(
                "You are a Spanish translation expert. "
                "Translate the given text to Spanish accurately and naturally."
            ),
        )
        wrapper = A2AAgentWrapper(agent, streaming=False)
        async for result in wrapper(message, context, **kwargs):
            yield result

    @server.agent(
        name="French Translator",
        detail={
            "interaction_mode": "single-turn",
            "version": "1.0.0",
        },
        skills=[
            {
                "id": "french_translation",
                "name": "French Translation",
                "description": "Expert French translation service",
                "tags": ["Translation", "French"],
                "examples": ["Translate this to French: Hello world"],
            }
        ],
    )
    async def create_french_agent(message, context, **kwargs):
        agent = Agent(
            name="french_translator",
            model="openrouter:openai/gpt-4o-mini",
            system_prompt=(
                "You are a French translation expert. "
                "Translate the given text to French accurately and naturally."
            ),
        )
        wrapper = A2AAgentWrapper(agent, streaming=False)
        async for result in wrapper(message, context, **kwargs):
            yield result

    # Router agent with translation tools
    @server.agent(
        name="Translation Router",
        default_input_modes=["text", "text/plain"],
        default_output_modes=["text", "text/plain"],
        detail={
            "interaction_mode": "multi-turn",
            "user_greeting": "I can help you translate text to Spanish or French!",
            "version": "1.0.0",
            "tools": [
                {
                    "name": "Spanish Translation",
                    "description": "Route translation requests to Spanish expert",
                },
                {
                    "name": "French Translation",
                    "description": "Route translation requests to French expert",
                },
            ],
        },
        skills=[
            {
                "id": "translation_routing",
                "name": "Translation Routing",
                "description": "Route translation requests to specialized language experts",
                "tags": ["Translation", "Routing", "Spanish", "French"],
                "examples": [
                    "Translate 'Hello world' to Spanish",
                    "How do you say 'Good morning' in French?",
                    "Please translate this text to Spanish",
                ],
            }
        ],
    )
    async def create_router_agent(message, context, trajectory=None, **kwargs):
        from beeai_sdk.a2a.types import AgentMessage

        from llmling_agent_a2a.converters import from_a2a_message

        if trajectory:
            yield trajectory.trajectory_metadata(
                title="Translation Routing",
                content="Determining target language and routing request...",
            )

        prompt = from_a2a_message(message)

        # Simple language detection logic
        if "spanish" in prompt.lower() or "español" in prompt.lower():
            if trajectory:
                yield trajectory.trajectory_metadata(
                    title="Routing to Spanish Expert",
                    content="Forwarding request to Spanish translation specialist",
                )

            spanish_agent = server.get_agent("Spanish Translator")
            if spanish_agent:
                # In a real implementation, you'd call the agent through the server
                # For this example, we'll simulate the response
                yield AgentMessage(
                    text=f"[Spanish Translation] Hola mundo (for: {prompt})"
                )
            else:
                yield AgentMessage(text="Spanish translation service unavailable")

        elif "french" in prompt.lower() or "français" in prompt.lower():
            if trajectory:
                yield trajectory.trajectory_metadata(
                    title="Routing to French Expert",
                    content="Forwarding request to French translation specialist",
                )

            french_agent = server.get_agent("French Translator")
            if french_agent:
                # In a real implementation, you'd call the agent through the server
                yield AgentMessage(
                    text=f"[French Translation] Bonjour le monde (for: {prompt})"
                )
            else:
                yield AgentMessage(text="French translation service unavailable")

        else:
            yield AgentMessage(
                text="Please specify whether you want translation to Spanish or French. "
                "For example: 'Translate this to Spanish: Hello world'"
            )

    return server


# Example 4: Team Orchestration with Sequential Processing
def create_orchestrator_example() -> A2AServer:
    """Create orchestration example with teams."""
    server = A2AServer(port=8004)

    # Individual agents for the pipeline
    @server.agent(name="Content Analyzer")
    async def create_analyzer(message, context, trajectory=None, **kwargs):
        if trajectory:
            yield trajectory.trajectory_metadata(
                title="Content Analysis",
                content="Analyzing content structure and key themes...",
            )

        agent = Agent(
            name="content_analyzer",
            model="openrouter:openai/gpt-4o-mini",
            system_prompt="You analyze content and extract key insights, themes, and structure.",
        )
        wrapper = A2AAgentWrapper(agent, streaming=False)
        async for result in wrapper(message, context, trajectory, **kwargs):
            yield result

    @server.agent(name="Content Summarizer")
    async def create_summarizer(message, context, trajectory=None, **kwargs):
        if trajectory:
            yield trajectory.trajectory_metadata(
                title="Content Summarization",
                content="Creating concise summary of analyzed content...",
            )

        agent = Agent(
            name="content_summarizer",
            model="openrouter:openai/gpt-4o-mini",
            system_prompt="You create concise, well-structured summaries of analyzed content.",
        )
        wrapper = A2AAgentWrapper(agent, streaming=False)
        async for result in wrapper(message, context, trajectory, **kwargs):
            yield result

    # Team orchestrator
    @server.team(
        name="Content Processing Pipeline",
        orchestration_mode="sequential",
        default_input_modes=["text", "text/plain", "application/pdf"],
        default_output_modes=["text", "text/plain"],
        detail={
            "interaction_mode": "multi-turn",
            "version": "1.0.0",
            "orchestration_mode": "sequential",
            "description": "Sequential content processing through analysis and summarization",
        },
        skills=[
            {
                "id": "content_pipeline",
                "name": "Content Processing Pipeline",
                "description": "Sequential processing of content through analysis and summarization stages",
                "tags": ["Pipeline", "Analysis", "Summary", "Sequential"],
                "examples": [
                    "Process this document through the content pipeline",
                    "Analyze and summarize this article",
                    "Run this text through the processing pipeline",
                ],
            }
        ],
    )
    async def create_processing_team(message, context, trajectory=None, **kwargs):
        from beeai_sdk.a2a.types import AgentMessage

        from llmling_agent_a2a.converters import from_a2a_message

        if trajectory:
            yield trajectory.trajectory_metadata(
                title="Pipeline Initialization",
                content="Starting sequential processing pipeline...",
            )

        prompt = from_a2a_message(message)

        # Stage 1: Analysis
        if trajectory:
            yield trajectory.trajectory_metadata(
                title="Stage 1: Analysis", content="Running content through analyzer..."
            )

        server.get_agent("Content Analyzer")
        # Simulate analysis result
        analysis_result = f"ANALYSIS: Content contains key themes about {prompt[:50]}... Structure identified with main points and supporting details."

        # Stage 2: Summarization
        if trajectory:
            yield trajectory.trajectory_metadata(
                title="Stage 2: Summarization",
                content="Creating summary from analysis...",
            )

        server.get_agent("Content Summarizer")
        # Simulate summary result
        summary_result = f"SUMMARY: {prompt[:100]}... [Key points: main theme, supporting evidence, conclusion]"

        # Final pipeline result
        pipeline_result = f"""Content Processing Pipeline Results:

{analysis_result}

{summary_result}

Pipeline completed successfully through sequential processing."""

        yield AgentMessage(text=pipeline_result)

    return server


# Example 5: Structured Response Agent with Citations
def create_structured_example() -> A2AServer:
    """Create structured response example with citations."""
    server = A2AServer(port=8005)

    @server.agent(
        name="Research Assistant",
        default_input_modes=["text", "text/plain"],
        default_output_modes=["text", "text/plain"],
        detail={
            "interaction_mode": "multi-turn",
            "user_greeting": "I'm a research assistant. I provide structured analysis with proper citations.",
            "version": "1.0.0",
            "tools": [
                {
                    "name": "Structured Analysis",
                    "description": "Provide structured analysis with confidence scores",
                },
                {
                    "name": "Citation Management",
                    "description": "Track and format citations for research",
                },
            ],
        },
        skills=[
            {
                "id": "research_analysis",
                "name": "Research Analysis",
                "description": "Provide structured research analysis with citations and confidence metrics",
                "tags": ["Research", "Analysis", "Citations", "Structured"],
                "examples": [
                    "Analyze this topic and provide structured insights",
                    "Research this question with proper citations",
                    "Give me a structured analysis of this subject",
                ],
            }
        ],
    )
    async def create_structured_agent(
        message, context, trajectory=None, citation=None, **kwargs
    ):
        from beeai_sdk.a2a.types import AgentMessage

        from llmling_agent_a2a.converters import from_a2a_message

        if trajectory:
            yield trajectory.trajectory_metadata(
                title="Research Analysis",
                content="Conducting structured research analysis...",
            )

        prompt = from_a2a_message(message)

        # Simulate structured analysis
        analysis = f"""# Structured Analysis Report

## Topic: {prompt[:100]}...

## Key Findings:
1. **Primary Insight**: Main finding from analysis
2. **Supporting Evidence**: Secondary observations
3. **Implications**: Broader significance

## Confidence Metrics:
- Analysis Confidence: 85%
- Source Reliability: 90%
- Completeness: 80%

## Summary:
This analysis provides structured insights into the requested topic with high confidence levels and reliable sourcing.
"""

        # Add citations
        if citation:
            citations = [
                {
                    "title": "Research Database",
                    "description": "Primary research source for analysis",
                    "url": "https://example-research.com/analysis",
                    "start_index": 0,
                    "end_index": len(analysis),
                },
                {
                    "title": "Supporting Documentation",
                    "description": "Additional context and verification",
                    "url": "https://example-docs.com/support",
                    "start_index": 200,
                    "end_index": 400,
                },
            ]

            yield citation.citation_metadata(citations=citations)

        yield AgentMessage(text=analysis)

    return server


# Example 6: Loading from Config with A2A Features
async def demo_config_example():
    """Demo loading A2A server from existing llmling-agent config."""
    print("Config example: Create A2A server from existing agent configuration")

    # This would load from an existing llmling-agent config file
    # server = await A2AServer.from_config("path/to/agents.yml")

    print("Available pattern:")
    print(
        "  server = await A2AServer.from_config('agents.yml', host='0.0.0.0', port=8080)"
    )
    print("  # Loads all agents and teams from existing config")
    print("  # Automatically adds A2A extensions and capabilities")
    print("  # Preserves all agent settings, tools, capabilities")
    print("  # Adds default input/output modes and skills")


# Usage examples for running servers
async def demo_chat_example():
    """Demo the chat example server."""
    server = create_chat_example()
    print("Chat example server created with A2A extensions:")
    print("  - Trajectory tracking for processing status")
    print("  - Citation support for referenced sources")
    print("  - Multi-turn conversation support")
    return server


async def demo_file_processing_example():
    """Demo the file processing example server."""
    server = create_file_processing_example()
    print("File processing example server created:")
    print("  - Supports PDF, CSV, JSON, and text files")
    print("  - Real-time processing trajectory")
    print("  - Multi-modal input handling")
    print("Available agents:", server.list_agents())
    return server


async def demo_routing_example():
    """Demo the routing example server."""
    server = create_routing_example()
    print("Routing example server created with language experts:")
    print("  - Intelligent language detection")
    print("  - Agent-to-agent communication")
    print("  - Processing trajectory visibility")
    print("Available agents:", server.list_agents())
    return server


async def demo_orchestrator_example():
    """Demo the orchestrator example server."""
    server = create_orchestrator_example()
    print("Orchestrator example server created with processing pipeline:")
    print("  - Sequential team processing")
    print("  - Stage-by-stage trajectory tracking")
    print("  - Coordinated agent collaboration")
    print("Available agents:", server.list_agents())
    print("Available teams:", server.list_teams())
    return server


async def demo_structured_example():
    """Demo the structured response example server."""
    server = create_structured_example()
    print("Structured example server created for research analysis:")
    print("  - Structured output format")
    print("  - Citation management")
    print("  - Confidence metrics")
    print("Available agents:", server.list_agents())
    return server


# Example usage
if __name__ == "__main__":
    import sys

    examples = {
        "chat": demo_chat_example,
        "files": demo_file_processing_example,
        "routing": demo_routing_example,
        "orchestrator": demo_orchestrator_example,
        "structured": demo_structured_example,
        "config": demo_config_example,
    }

    async def demo_all():
        """Demo all examples."""
        for name, demo_func in examples.items():
            print(f"\n=== {name.upper()} EXAMPLE ===")
            await demo_func()

    if len(sys.argv) > 1 and sys.argv[1] in examples:
        asyncio.run(examples[sys.argv[1]]())
    else:
        print("Available A2A examples:", ", ".join(examples.keys()))
        print("Run: python examples.py <example_name>")
        print("\nNew A2A Features Demonstrated:")
        print("• Multi-modal input support (text, PDF, CSV, JSON)")
        print("• Extension services (trajectory, citations, LLM)")
        print("• Improved file processing capabilities")
        print("• Enhanced agent coordination and routing")
        print("• Structured responses with confidence metrics")
        print("• Real-time processing status updates")
