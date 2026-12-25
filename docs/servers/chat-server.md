---
title: Chat Server
description: Agents answering people on Telegram, Slack, Discord and by email
icon: material/chat-processing
---

# Chat Server

`agentpool serve-chat` puts the pool's agents on chat platforms: a Telegram bot, a Slack app,
a Discord bot or a mailbox. People talk to the agent like to anyone else in that chat; each
chat is a conversation of its own that survives restarts.

```bash
pip install "agentpool[bot]"   # Telegram, Slack (Discord and email need nothing extra)
agentpool serve-chat config.yml
agentpool serve-chat config.yml --agent assistant   # agent of channels that name none
```

See [`serve-chat`](../cli/serve-chat.md) for all CLI options.

## Configuration

The channels are listed in the manifest's `chat_server` section; each one listed runs. Tokens
and passwords usually come from the environment (`${VAR}`).

```yaml
agents:
  assistant:
    type: native
    model: openai:gpt-5-mini
    tools:
      - type: cron  # reminders: results come back to the chat they were set in

chat_server:
  agent: assistant  # default agent of the channels (else the pool's default agent)
  approval_timeout: 300  # seconds a tool approval waits for an answer (then: denied)
  channels:
    - type: telegram
      token: ${TELEGRAM_BOT_TOKEN}
      allow_from: ["123456789", "alice"]  # user IDs or user names
    - type: slack
      bot_token: ${SLACK_BOT_TOKEN}
      app_token: ${SLACK_APP_TOKEN}
      allow_from: ["U0123ABCD"]
      group_policy: mention  # in channels: answer when mentioned (the default)
    - type: discord
      name: discord-team  # unique name (default: the type)
      agent: assistant
      token: ${DISCORD_BOT_TOKEN}
      allow_from: ["*"]  # everyone (opt-in)
    - type: email
      imap_host: imap.example.com
      imap_username: agent@example.com
      imap_password: ${MAIL_PASSWORD}
      smtp_host: smtp.example.com
      smtp_username: agent@example.com
      smtp_password: ${MAIL_PASSWORD}
      allow_from: ["me@example.com"]
```

## Who the agent answers

Agents have tools, so access is opt-in:

- **`allow_from`** lists who may talk to the agent: platform user IDs, user names (Telegram,
  Discord) or addresses (email). **Empty means nobody.** `"*"` admits everyone. A sender that is
  not admitted gets no answer, and their IDs are logged once (`Sender not allowed`), so you can
  copy them into the list.
- **`group_policy`** (Telegram groups, Slack channels, Discord guilds): `mention` (default)
  answers only messages that mention the bot or reply to it, `open` every message of an allowed
  sender, `disabled` none. Direct messages only need the allowlist.
- Email ignores mail sent by programs (`Auto-Submitted`, bulk and list mail) and mail from its
  own address, so two bots never answer each other forever. Answers are marked
  `Auto-Submitted: auto-replied`.

## Conversations

- Each chat (channel + chat ID: a Telegram chat, a Slack conversation, a Discord channel, a
  sender address) continues a standing session `chat/<channel>/<chat id>`. Sessions live in the
  pool's session registry and storage, so a chat continues where it was after a restart.
- `/new` starts a fresh conversation for that chat (the old one stays stored); `/help` explains
  the commands. Slack keeps `/` for its own commands: write `!new` and `!help` there.
- A chat's messages run one turn after another, in order; different chats run at the same time.
  While a turn runs, the chat shows it: a typing indicator (Telegram, Discord) or a reaction on
  the message (Slack, `working_reaction`).
- Replies are split to the platform's limit (Telegram 4096, Discord 2000 characters, Slack in
  readable parts); code blocks cut in two are closed and reopened. Markdown is converted to what
  the platform shows (Telegram HTML, Slack mrkdwn; tables become lists).
- In group chats the prompt says who wrote it (`[alice]: ...`). Files people send are downloaded
  to a temporary directory (at most `max_media_bytes` each, `max_media_total_bytes` in all,
  oldest dropped first; removed when the server stops) and named in the prompt with their path.
  Telegram voice messages are transcribed with Groq's Whisper when `groq_api_key` (or
  `GROQ_API_KEY`) is set.

## Approvals and questions

When the agent wants to run a tool that needs approval, it asks in the chat and the next message
answers: **yes**, **always** (this tool, for the rest of the conversation), **no** (optionally
with what to do instead), **stop** (deny and end the turn), or **rule N** for a rule the agent's
backend proposes. No answer within `approval_timeout`: denied. Questions of MCP servers
(elicitations) are asked field by field; **cancel** cancels.

The question is posted where the answer goes (Slack: the message's thread), and only the person
whose message started the turn can answer it. In a group their answer needs no mention; messages
of others, and messages sent before the question appeared, are handled as new messages. In email
the answer is the reply's new text (the quoted mail below it is ignored).

## Messages outside a reply

Each turn has a `send_message(text, file_paths)` tool that writes to its own chat (and no other),
for progress on long tasks or to send files. Files are read through the agent's execution
environment, like the `read` tool, and only from below its working directory (symlinks are
resolved first), or files people sent in the chat; URLs and other protocols are refused, and
files larger than `max_media_bytes` too. If one file is refused, nothing is sent. Jobs of the [cron toolset](../configuration/toolsets/more.md#cron)
created in a chat send their results to that chat. The last result of a job that ran while
`serve-chat` didn't (in an editor with the same config) is sent when it runs again.

## Platforms

- **Telegram**: create a bot with @BotFather. Long polling, no public address needed.
- **Slack**: an app with Socket Mode on, a bot token (`xoxb-`, scopes `chat:write`,
  `reactions:write`, `files:read`, `files:write`, `app_mentions:read`, `im:history`,
  `channels:history`) and an app-level token (`xapp-`, `connections:write`); subscribe to the
  `message.im`, `message.channels` and `app_mention` events.
- **Discord**: a bot with the Message Content intent. Dropped gateway connections are resumed;
  REST calls wait out the rate limits. Replies never ping anyone (`allowed_mentions` empty).
- **Email**: IMAP (polled every `poll_interval` seconds; new mail is marked read) and SMTP.

## Configuration Reference

/// mknodes
{{ "agentpool_config.chat_channels.ChatServerConfig" | schema_to_markdown(display_mode="yaml", header_style="pymdownx", wrapped_in="chat_server", header_level=3) }}
///

/// mknodes
{{ "agentpool_config.chat_channels.ChatChannelConfig" | union_to_markdown(display_mode="yaml", header_style="pymdownx", header_level=3) }}
///
