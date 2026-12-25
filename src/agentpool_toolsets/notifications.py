"""Apprise-based notifications toolset implementation."""

import asyncio
from typing import TYPE_CHECKING, Any

from schemez.functionschema.typedefs import OpenAIFunctionDefinition

from agentpool.log import get_logger
from agentpool.resource_providers import ResourceProvider


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from agentpool.tools.base import Tool


logger = get_logger(__name__)


def get_schema(channel_names: list[str] | None) -> OpenAIFunctionDefinition:
    properties: dict[str, Any] = {
        "message": {"type": "string", "description": "The notification message body"},
        "title": {"type": "string", "description": "Optional notification title"},
    }

    if channel_names:
        properties["channel"] = {
            "type": "string",
            "enum": channel_names,
            "description": "Send to a specific channel. If not specified, sends to all channels.",
        }
    else:
        properties["channel"] = {
            "type": "string",
            "description": "Send to a specific channel. If not specified, sends to all channels.",
        }

    return OpenAIFunctionDefinition(
        name="send_notification",
        description=(
            "Send a notification via configured channels. "
            "Specify a channel name to send to that channel only, "
            "or omit to broadcast to all channels."
        ),
        parameters={"type": "object", "properties": properties, "required": ["message"]},
    )


class NotificationsTools(ResourceProvider):
    """Provider for Apprise-based notification tools.

    Provides a send_notification tool that can send messages via
    various notification services (Slack, Telegram, Email, etc.)
    configured through Apprise URLs.
    """

    def __init__(
        self,
        channels: Mapping[str, str | list[str]],
        name: str = "notifications",
    ) -> None:
        """Initialize notifications provider.

        Args:
            channels: Named notification channels mapping to Apprise URL(s).
                      Values can be a single URL string or list of URLs.
            name: Provider name
        """
        import apprise

        super().__init__(name=name)
        self.channels = channels
        self._tools: list[Tool] | None = None
        # One for each channel: a channel's name is no Apprise tag (these are split into words,
        # and "all" and "always" have a meaning)
        self._apprise: dict[str, apprise.Apprise] = {}
        self._invalid: list[str] = []
        """Channels with a URL that Apprise doesn't take."""
        for channel_name, urls in self.channels.items():
            # Normalize to list
            url_list = [urls] if isinstance(urls, str) else urls
            self._apprise[channel_name] = targets = apprise.Apprise()
            # Not a loop with `all()`: the valid ones are added in any case
            added = [targets.add(url) for url in url_list]
            if not all(added):
                self._invalid.append(channel_name)
                numbers = [number for number, ok in enumerate(added, 1) if not ok]
                # Without the URL: it can hold a password
                logger.error("Invalid notification URL", channel=channel_name, numbers=numbers)

    async def get_tools(self) -> Sequence[Tool]:
        """Get notification tools with dynamic schema based on configured channels."""
        if self._tools is not None:
            return self._tools

        channel_names = sorted(self.channels.keys())
        schema = get_schema(channel_names)
        tool = self.create_tool(self.send_notification, schema_override=schema, open_world=True)
        self._tools = [tool]
        return self._tools

    async def send_notification(
        self,
        message: str,
        title: str | None = None,
        channel: str | None = None,
    ) -> dict[str, Any]:
        """Send a notification via configured channels.

        Args:
            message: The notification message body
            title: Optional notification title
            channel: Send to specific channel, or all if not specified

        Returns:
            Result dict with success status and details
        """
        if channel:
            if channel not in self.channels:
                return {
                    "success": False,
                    "error": f"Unknown channel: {channel}",
                    "available_channels": list(self.channels.keys()),
                }
            names = [channel]
            target_desc = f"channel '{channel}'"
        else:
            names = [n for n, targets in self._apprise.items() if targets or n in self._invalid]
            target_desc = "all channels"

        logger.info("Sending notification", target=target_desc, title=title, length=len(message))

        sent = await asyncio.gather(
            *(self._apprise[n].async_notify(body=message, title=title or "") for n in names),
            return_exceptions=True,
        )
        errors = [result for result in sent if isinstance(result, BaseException)]
        for error in errors:
            logger.error("Failed to send notification", target=target_desc, exc_info=error)
        failed = [
            name
            for name, result in zip(names, sent, strict=True)
            if isinstance(result, BaseException) or not result
        ]
        invalid = [n for n in names if n in self._invalid]
        if names and not failed and not invalid:
            logger.info("Notification sent successfully", target=target_desc)
            return {
                "success": True,
                "target": target_desc,
                "message": "Notification sent successfully",
            }
        logger.warning("Notification may have partially failed", target=target_desc)
        report: dict[str, Any] = {
            "success": False,
            "target": target_desc,
            "message": "Notification delivery may have failed for some channels",
        }
        if failed:
            report["failed_channels"] = failed
        if invalid:
            report["channels_with_an_invalid_url"] = invalid
        if errors:
            report["error"] = "; ".join(str(error) for error in errors)
        return report
