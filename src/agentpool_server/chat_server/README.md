# Chat server (`agentpool serve-chat`)

Agents answering people on chat platforms: Telegram, Slack, Discord, email. User docs:
`docs/servers/chat-server.md`. Config: `chat_server` in the manifest
(`agentpool_config/chat_channels.py`).

## Design

Direct, no message bus: **channel → server → agent session → channel reply**.

- `channel.py`: `ChatChannel`, one platform connection. `run()` connects and receives until
  cancelled (reconnecting by itself, raising on fatal errors such as a rejected token). It
  admits a sender (`admits`: group policy, then allowlist; deny by default, denied IDs logged
  once) *before* downloading anything, then hands an `IncomingMessage` to the host
  (`ChannelHost.receive`). `send_text` splits and converts Markdown; `working()` is the
  typing indicator / reaction while a turn runs.
- `server.py`: `ChatServer(BaseServer)`. Runs the channels side by side (one failing doesn't
  stop the others) and registers each as a chat route (`agentpool.messaging.chat_routes`).
  `receive` answers `/help` locally, resolves a pending question, or queues the message for
  its chat. Each chat (`ChatAddress`: channel name + chat ID) has a queue drained by one
  worker task: a chat's turns run in order, different chats concurrently (agents without
  concurrent sessions serialize through `BaseAgent.session_turn`).
- `sessions.py`: the standing session of a chat, `chat/<channel>/<chat id>` (unsafe
  characters cleaned and hashed: session IDs become file names), opened through
  `pool.sessions.open` so it is restored from storage after a restart. `/new` bumps the
  chat's generation (`chat/<channel>/<chat id>/<n>`), kept in a small JSON state file.
- `asking.py`: `ChatInputProvider`, given to each turn (`run(input_provider=...)`). Tool
  approvals are asked as a message (yes / always / no + reason / stop / rule N); MCP
  elicitations field by field; no answer within `approval_timeout` denies. Questions of one
  chat are asked one at a time, in the thread of the message whose turn asks. Only that
  message's sender answers (`_Question.sender_id`), and only after the question is posted;
  channels admit that sender's group messages without a mention meanwhile
  (`ChannelHost.awaits_answer`). Channels put platform context (an email's sender and
  subject) into `IncomingMessage.context`, which only the prompt shows: commands and answers
  are read from `text`.
- Each turn runs with a `SessionEnvironment` holding a `ChatScope` provider: its
  `send_message` tool writes to that chat only (no shared mutable target; files only from
  below the agent environment's working directory, read through its file system, or from the
  server's media directory; no URLs; symlinks resolved; size checked before reading), and
  `current_chat()` tells tools which chat the turn belongs to: the cron toolset stores it as
  the job's `deliver_to`, and delivers results through the chat routes while the server runs
  in the same process.
- Shutdown: the chats' turns are cancelled first, while their channels can still send,
  then the channels stop (an email fetch in its thread is aborted by closing its socket).
- `media.py`: downloads go to one temporary directory per server, with a per-file and a total
  size limit (oldest evicted), removed on stop.
- `formatting.py`: `split_markdown` (paragraph / line / word boundaries, code fences closed
  and reopened across messages), Telegram HTML, Slack mrkdwn, tables as lists.

## Platforms

- Telegram (`channels/telegram.py`): python-telegram-bot's `Bot`, our own long-polling loop
  (backoff, `RetryAfter`). Group messages need a mention or a reply to the bot. Voice
  messages are transcribed with Groq Whisper when a key is configured (`groq_api_key`,
  else `GROQ_API_KEY`).
- Slack (`channels/slack.py`): slack_sdk Socket Mode (it reconnects itself). The
  `message` + `app_mention` pair of a mention is handled once. A reaction marks messages
  being worked on (Slack apps have no typing indicator).
- Discord (`channels/discord.py`): our own Gateway client (websockets) with heartbeat ACK
  tracking (zombie connections are dropped), RESUME with session ID / resume URL / sequence,
  re-IDENTIFY after close codes 4007 / 4009 or a non-resumable INVALID_SESSION, fatal close
  codes (4004, 4010-4014) end the channel. To resume it closes with 4000 (1000 / 1001 end
  the session on Discord's side); a resume URL that can't be reached falls back to the
  default gateway; the backoff resets after READY / RESUMED. REST calls wait out per-route
  and global rate limits. Attachments are downloaded with a client of their own (the bot
  token only goes to the API). Replies never ping (`allowed_mentions: {parse: []}`).
- Email (`channels/email.py`): IMAP polling (`UNSEEN`, marked read) in a thread, SMTP
  replies threaded with `In-Reply-To` / `Re:`. Mail sent by programs (`Auto-Submitted`,
  `Precedence: bulk/list`, `List-Id`) and from the channel's own address is ignored; replies
  carry `Auto-Submitted: auto-replied`.

## What the old `agentpool_bot` had that is gone, and why

`agentpool_bot` (a February 2026 port of nanobot) was never wired up: nothing consumed its
inbound queue and there was no CLI command. It was replaced by this server.

- **MessageBus** (inbound / outbound queues, two competing outbound dispatchers): the direct
  design needs no bus; the per-chat queues order the turns.
- **WhatsApp**: needed a Node.js Baileys bridge that was never shipped.
- **HeartbeatService** (periodic prompts): a time trigger (`triggers: [{type: time, ...}]`)
  or a cron job does it.
- **MessageTools** (`send_message` with one shared, mutable default target): racy between
  concurrent chats; replaced by the per-turn `ChatScope`.
- **Email `consent_granted`, `auto_reply_enabled`, historical date search**: listing the
  channel is the consent; the date search had no caller.
- **The cron service** moved to `agentpool_toolsets/cron/` (per-agent stores, standing job
  sessions, delivery to chats).

## Open edges

- Images reach the agent as file paths in the prompt, not as image content (agent types
  differ in what they accept).
- Email attachments of incoming mail are not downloaded (the body is).
- Approvals are text answers; no platform buttons.
