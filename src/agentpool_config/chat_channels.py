"""Configuration of the chat server: the chat platforms agents talk on (``serve-chat``)."""

from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import ConfigDict, Field, SecretStr, model_validator
from schemez import Schema


if TYPE_CHECKING:
    from agentpool_server.chat_server.channel import ChannelHost, ChatChannel


GroupPolicy = Literal["mention", "open", "disabled"]
"""When the bot answers in group chats (channels, guilds, groups):

- ``mention``: only messages that mention the bot (or reply to it)
- ``open``: every message of an allowed sender
- ``disabled``: never (direct messages only)
"""

CHANNEL_NAME_PATTERN = r"^[A-Za-z0-9._-]+$"
"""What a channel name may hold (it is part of session IDs and of chat addresses)."""

ALLOW_EVERYONE = "*"
"""``allow_from`` entry admitting every sender."""


def _expand_secret(name: str, secret: SecretStr) -> str:
    """The secret of field ``name``, with ``${VAR}`` references resolved."""
    from agentpool.utils.env_refs import expand_env_refs

    return expand_env_refs({name: secret.get_secret_value()})[name]


class BaseChatChannelConfig(Schema):
    """What every chat channel has: its name, its agent and who may talk to it."""

    type: str = Field(title="Channel type")
    """Type discriminator of the channel."""

    name: str | None = Field(
        default=None,
        title="Channel name",
        examples=["support", "family"],
        pattern=CHANNEL_NAME_PATTERN,
    )
    """Unique name of the channel in the server (default: its type; letters, digits,
    ``.``, ``_``, ``-``).

    Part of each chat's session ID (``chat/<name>/<chat id>``) and of the address cron jobs
    created in a chat deliver to: changing it starts the chats over.
    """

    agent: str | None = Field(default=None, title="Agent", examples=["assistant"])
    """The agent answering on this channel (default: the server's ``--agent``, else the
    ``chat_server.agent``, else the pool's default agent)."""

    allow_from: list[str] = Field(
        default_factory=list,
        title="Allowed senders",
        examples=[["123456789", "alice"], ["*"]],
    )
    """Who may talk to the agent: platform user IDs, user names or addresses.

    Empty: nobody (the agent has tools, so access is opt-in). ``"*"``: everyone. A denied
    sender's ID is logged once, so it can be added here.
    """

    def get_channel(self, host: ChannelHost) -> ChatChannel:
        """Create the channel."""
        raise NotImplementedError

    @property
    def channel_name(self) -> str:
        """The channel's name in the server."""
        return self.name or self.type


class TelegramChannelConfig(BaseChatChannelConfig):
    """A Telegram bot (long polling: no public address needed).

    ``allow_from`` takes user IDs and user names (with or without ``@``).
    """

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "Telegram"})

    type: Literal["telegram"] = Field("telegram", init=False)
    """Telegram channel."""

    token: SecretStr = Field(title="Bot token", examples=["${TELEGRAM_BOT_TOKEN}"])
    """Token of the bot (from @BotFather)."""

    group_policy: GroupPolicy = Field(default="mention", title="Group policy")
    """When the bot answers in groups (``mention``: when mentioned or replied to)."""

    proxy: str | None = Field(default=None, title="Proxy", examples=["socks5://127.0.0.1:1080"])
    """Proxy URL for the Bot API."""

    groq_api_key: SecretStr | None = Field(
        default=None, title="Groq API key", examples=["${GROQ_API_KEY}"]
    )
    """Key for transcribing voice messages with Groq's Whisper (default: ``GROQ_API_KEY``
    from the environment). Without one, voice messages reach the agent as files."""

    def resolved_token(self) -> str:
        """The bot token, with ``${VAR}`` references resolved."""
        return _expand_secret("token", self.token)

    def resolved_groq_api_key(self) -> str | None:
        """The configured Groq key, with ``${VAR}`` references resolved."""
        if self.groq_api_key is None:
            return None
        return _expand_secret("groq_api_key", self.groq_api_key)

    def get_channel(self, host: ChannelHost) -> ChatChannel:
        """Create the Telegram channel."""
        from agentpool_server.chat_server.channels.telegram import TelegramChannel

        return TelegramChannel(self, host)


class SlackChannelConfig(BaseChatChannelConfig):
    """A Slack app over Socket Mode (no public address needed).

    Needs a bot token (``xoxb-``, scopes ``chat:write``, ``reactions:write``,
    ``files:read``, ``files:write``, ``app_mentions:read``, ``im:history``,
    ``channels:history``) and an app-level token (``xapp-``, ``connections:write``).
    ``allow_from`` takes Slack user IDs (``U0123ABCD``).
    """

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "Slack"})

    type: Literal["slack"] = Field("slack", init=False)
    """Slack channel."""

    bot_token: SecretStr = Field(title="Bot token", examples=["${SLACK_BOT_TOKEN}"])
    """Bot user OAuth token (``xoxb-...``)."""

    app_token: SecretStr = Field(title="App token", examples=["${SLACK_APP_TOKEN}"])
    """App-level token for Socket Mode (``xapp-...``)."""

    group_policy: GroupPolicy = Field(default="mention", title="Channel policy")
    """When the bot answers in channels (``mention``: when mentioned)."""

    reply_in_thread: bool = Field(default=True, title="Reply in thread")
    """Answer channel messages in a thread (direct messages are answered inline)."""

    working_reaction: str | None = Field(default="eyes", title="Working reaction")
    """Reaction on a message while the agent works on it (None: none)."""

    def resolved_bot_token(self) -> str:
        """The bot token, with ``${VAR}`` references resolved."""
        return _expand_secret("bot_token", self.bot_token)

    def resolved_app_token(self) -> str:
        """The app-level token, with ``${VAR}`` references resolved."""
        return _expand_secret("app_token", self.app_token)

    def get_channel(self, host: ChannelHost) -> ChatChannel:
        """Create the Slack channel."""
        from agentpool_server.chat_server.channels.slack import SlackChannel

        return SlackChannel(self, host)


class DiscordChannelConfig(BaseChatChannelConfig):
    """A Discord bot over the Gateway (resumes dropped sessions).

    The bot needs the Message Content intent. ``allow_from`` takes user IDs and user names.
    """

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "Discord"})

    type: Literal["discord"] = Field("discord", init=False)
    """Discord channel."""

    token: SecretStr = Field(title="Bot token", examples=["${DISCORD_BOT_TOKEN}"])
    """Token of the bot."""

    group_policy: GroupPolicy = Field(default="mention", title="Guild policy")
    """When the bot answers in guild channels (``mention``: when mentioned or replied to)."""

    intents: int = Field(default=37377, title="Gateway intents")
    """Gateway intents (default: guilds, guild messages, direct messages, message content)."""

    def resolved_token(self) -> str:
        """The bot token, with ``${VAR}`` references resolved."""
        return _expand_secret("token", self.token)

    def get_channel(self, host: ChannelHost) -> ChatChannel:
        """Create the Discord channel."""
        from agentpool_server.chat_server.channels.discord import DiscordChannel

        return DiscordChannel(self, host)


class EmailChannelConfig(BaseChatChannelConfig):
    """A mailbox: new mail is polled over IMAP, answers go out over SMTP.

    Each sender address is a chat. ``allow_from`` takes addresses. Automatic mail
    (``Auto-Submitted``, bulk and list mail) and mail from the channel's own address are
    ignored, so two bots can't answer each other forever.
    """

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "Email"})

    type: Literal["email"] = Field("email", init=False)
    """Email channel."""

    imap_host: str = Field(title="IMAP host", examples=["imap.example.com"])
    """IMAP server."""

    imap_port: int = Field(default=993, title="IMAP port")
    """IMAP port."""

    imap_username: str = Field(title="IMAP user")
    """IMAP login."""

    imap_password: SecretStr = Field(title="IMAP password", examples=["${IMAP_PASSWORD}"])
    """IMAP password."""

    imap_mailbox: str = Field(default="INBOX", title="Mailbox")
    """Mailbox to watch."""

    imap_use_ssl: bool = Field(default=True, title="IMAP over SSL")
    """Connect to IMAP over SSL."""

    smtp_host: str = Field(title="SMTP host", examples=["smtp.example.com"])
    """SMTP server."""

    smtp_port: int = Field(default=587, title="SMTP port")
    """SMTP port."""

    smtp_username: str = Field(title="SMTP user")
    """SMTP login."""

    smtp_password: SecretStr = Field(title="SMTP password", examples=["${SMTP_PASSWORD}"])
    """SMTP password."""

    smtp_security: Literal["starttls", "ssl", "none"] = Field(
        default="starttls", title="SMTP security"
    )
    """How the SMTP connection is secured."""

    from_address: str | None = Field(default=None, title="From address")
    """Sender of answers (default: the SMTP user)."""

    poll_interval: float = Field(default=30.0, ge=5.0, title="Poll interval (seconds)")
    """How often the mailbox is checked."""

    max_body_chars: int = Field(default=12000, title="Maximum body length")
    """Longer mail bodies are cut to this many characters."""

    default_subject: str = Field(default="Message from your agent", title="Default subject")
    """Subject of mail that answers nothing (a cron job's result)."""

    def resolved_imap_password(self) -> str:
        """The IMAP password, with ``${VAR}`` references resolved."""
        return _expand_secret("imap_password", self.imap_password)

    def resolved_smtp_password(self) -> str:
        """The SMTP password, with ``${VAR}`` references resolved."""
        return _expand_secret("smtp_password", self.smtp_password)

    def get_channel(self, host: ChannelHost) -> ChatChannel:
        """Create the email channel."""
        from agentpool_server.chat_server.channels.email import EmailChannel

        return EmailChannel(self, host)


ChatChannelConfig = Annotated[
    TelegramChannelConfig | SlackChannelConfig | DiscordChannelConfig | EmailChannelConfig,
    Field(discriminator="type"),
]
"""A chat platform the chat server listens on."""


class ChatServerConfig(Schema):
    """The chat server (``agentpool serve-chat``): agents on chat platforms.

    Each chat (channel + chat ID) has a standing session, ``chat/<channel>/<chat id>``,
    kept in the pool's storage and resumed after a restart. ``/new`` starts a fresh one.
    """

    model_config = ConfigDict(json_schema_extra={"x-doc-title": "Chat Server"})

    agent: str | None = Field(default=None, title="Default agent", examples=["assistant"])
    """The agent of channels that name none (default: the pool's default agent)."""

    channels: list[ChatChannelConfig] = Field(default_factory=list, title="Channels")
    """The chat platforms to listen on (each one listed runs)."""

    approval_timeout: float = Field(default=300.0, gt=0, title="Approval timeout (seconds)")
    """How long a tool approval or question waits for an answer in the chat (then: denied)."""

    max_media_bytes: int = Field(default=20 * 1024 * 1024, gt=0, title="Maximum file size")
    """Larger files are neither downloaded from nor sent to a chat."""

    max_media_total_bytes: int = Field(
        default=200 * 1024 * 1024, gt=0, title="Maximum media cache size"
    )
    """Downloaded files are kept in a temporary directory up to this size (oldest dropped
    first); it is removed when the server stops."""

    state_path: str | None = Field(
        default=None, title="State file", examples=["~/.local/share/agentpool/chat.json"]
    )
    """Where the server notes which session each chat continues (after ``/new``).

    Default: ``chat_sessions.json`` in the user data directory.
    """

    @model_validator(mode="after")
    def _unique_names(self) -> Self:
        names = [channel.channel_name for channel in self.channels]
        if duplicates := sorted({name for name in names if names.count(name) > 1}):
            msg = f"Chat channel names must be unique (set 'name'): {', '.join(duplicates)}"
            raise ValueError(msg)
        return self
