"""Resource management commands."""

from slashed import CommandContext, CommandError

from agentpool.agents.context import AgentContext  # noqa: TC001
from agentpool.log import get_logger
from agentpool.messaging.context import NodeContext  # noqa: TC001
from agentpool_commands.base import AgentCommand, NodeCommand
from agentpool_commands.markdown_utils import format_table


logger = get_logger(__name__)


class ListResourcesCommand(NodeCommand):
    """Display all resources available to the agent.

    Shows:
    - Resource names and descriptions
    - Resource types and URIs
    - Whether parameters are supported
    - MIME types

    Resource types can be:
    - path: Files or URLs
    - text: Raw text content
    - cli: Command line tools
    - source: Python source code
    - callable: Python functions
    - image: Image files

    Use /show-resource for detailed information about specific resources.
    """

    name = "list-resources"
    category = "resources"

    async def execute_command(self, ctx: CommandContext[NodeContext]) -> None:
        """List available resources.

        Args:
            ctx: Command context
        """
        if ctx.context.pool is None:
            raise ValueError("AgentPool instance not found")

        try:
            fs = ctx.context.pool.vfs_registry.get_fs()
            root = await fs._ls("/", detail=True)

            rows = []
            for entry in root:
                name = entry["name"].strip("/")
                info = await fs._info(name)

                rows.append({
                    "Resource": name,
                    "Type": info.get("type", "unknown"),
                    "URI": info.get("uri", ""),
                    "Description": info.get("description", ""),
                })

            headers = ["Resource", "Type", "URI", "Description"]
            table = format_table(headers, rows)
            await ctx.print(f"## 📁 Available Resources\n\n{table}")
        except Exception as e:  # noqa: BLE001
            await ctx.print(f"❌ **Failed to list resources:** {e}")


class ShowResourceCommand(NodeCommand):
    """Display a resource, or a folder of one, and the files in it.

    Shows:
    - Resource metadata (type, URI, description)
    - Its files and folders

    Examples:
      /show-resource docs
      /show-resource docs/guides
    """

    name = "show-resource"
    category = "resources"

    async def execute_command(
        self,
        ctx: CommandContext[NodeContext],
        name: str,
        **kwargs: str,
    ) -> None:
        """Show details or content of a resource.

        Args:
            ctx: Command context
            name: Resource name to show (or resource/folder)
            **kwargs: Additional parameters for the resource
        """
        if ctx.context.pool is None:
            raise ValueError("No pool available")
        try:
            fs = ctx.context.pool.vfs_registry.get_fs()

            # Get resource info
            try:
                info = await fs._info(name)
            except Exception as e:  # noqa: BLE001
                await ctx.print(f"❌ **Resource** `{name}` **not found:** {e}")
                return

            sections = [f"## 📁 Resource: {name}\n"]
            if typ := info.get("type"):
                sections.append(f"**Type:** `{typ}`")
            if uri := info.get("uri"):
                sections.append(f"**URI:** `{uri}`")
            if desc := info.get("description"):
                sections.append(f"Description: {desc}")
            if mime := info.get("mime_type"):
                sections.append(f"MIME Type: {mime}")

            # Try to list contents
            try:
                listing = await fs._ls(name, detail=False)
                if listing:
                    sections.extend(["\n# Contents:", "```", *listing, "```"])
            except Exception as e:  # noqa: BLE001
                sections.append(f"\nFailed to list contents: {e}")

            await ctx.print("\n".join(sections))
        except Exception as e:  # noqa: BLE001
            await ctx.print(f"❌ **Error accessing resource:** {e}")


class AddResourceCommand(AgentCommand):
    """Add content from a resource to the next message.

    Examples:
      /add-resource docs                   # All its files
      /add-resource docs --pattern "*.md"  # Some of them
      /add-resource docs/guide.md          # A file or folder
      /add-resource docs/guides/*.md
    """

    name = "add-resource"
    category = "resources"

    async def execute_command(
        self,
        ctx: CommandContext[AgentContext],
        resource_path: str,
        *,
        pattern: str | None = None,
        **kwargs: str,
    ) -> None:
        """Add resource content as context for the next message.

        Args:
            ctx: Command context
            resource_path: Resource name or resource/path
            pattern: Pattern for filtering files
            **kwargs: Additional parameters for the resource
        """
        if ctx.context.pool is None:
            raise ValueError("No pool available")
        try:
            # Parse resource name and path
            parts = resource_path.split("/", 1)
            resource_name = parts[0]
            path = parts[1] if len(parts) > 1 else ""

            registry = ctx.context.pool.vfs_registry
            history = ctx.context.agent.active_session.history

            if path and "*" not in path:  # A file or folder
                files = [resource_path]
            else:  # Those of the whole resource, or the ones matching the path
                found = await registry.query(resource_name, pattern=path or pattern or "**/*")
                files = [file.removeprefix("union://") for file in found]
                if not (files or path or pattern) and not await registry.get_fs()._isdir(
                    resource_name
                ):
                    files = [resource_name]  # The resource is a single file
            contents: dict[str, str] = {}
            skipped: list[str] = []
            for file in files:
                try:
                    contents[file] = await registry.get_content(file)
                except UnicodeDecodeError:
                    if len(files) == 1:
                        raise
                    skipped.append(file)
            for file, content in contents.items():  # Once all are read: all or none
                history.add_context_message(content, source=file, **kwargs)
            if path and "*" not in path:
                msg = f"Added {resource_path!r} to context"
            elif path:
                msg = f"Added {len(contents)} files from {resource_name!r} matching {path!r}"
            else:
                mark = "✅ " if contents else ""
                msg = f"{mark}**Added {len(contents)} files from** `{resource_name}`"
            if skipped:
                msg += f" (not text, left out: {', '.join(skipped)})"

            await ctx.print(msg)

        except Exception as e:
            msg = f"Error loading resource: {e}"
            logger.exception(msg)
            raise CommandError(msg) from e
