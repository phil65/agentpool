"""Utilities for database storage."""

from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic_ai import RunUsage
from sqlalchemy import Column, and_, inspect
from sqlmodel import desc, select

from agentpool.log import get_logger
from agentpool.messaging import ChatMessage, TokenCost
from agentpool.storage import deserialize_messages
from agentpool_storage.models import ConversationData
from agentpool_storage.sql_provider.models import Conversation


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy import Connection
    from sqlmodel.sql.expression import SelectOfScalar

    from agentpool_config.session import SessionQuery
    from agentpool_storage.sql_provider.models import Message


logger = get_logger(__name__)


def aggregate_token_usage(messages: Sequence[ChatMessage[str]]) -> RunUsage:
    """Sum up tokens from a sequence of messages."""
    usage = RunUsage()
    for msg in messages:
        usage += msg.usage
    return usage


def to_chat_message(db_message: Message) -> ChatMessage[str]:
    """Convert database message to ChatMessage."""
    cost_info = None
    if db_message.cost is not None:
        cost_info = TokenCost(total_cost=Decimal(db_message.cost))
    return ChatMessage[str](
        message_id=db_message.id,
        session_id=db_message.session_id,
        parent_id=db_message.parent_id,
        content=db_message.content,
        role=db_message.role,  # type: ignore
        name=db_message.name,
        model_name=db_message.model,
        cost_info=cost_info,
        usage=RunUsage(
            input_tokens=db_message.input_tokens or 0,
            output_tokens=db_message.output_tokens or 0,
        ),
        response_time=db_message.response_time,
        timestamp=db_message.timestamp,
        provider_name=db_message.provider_name,
        provider_response_id=db_message.provider_response_id,
        messages=deserialize_messages(db_message.messages),
        finish_reason=db_message.finish_reason,  # type: ignore
        metadata=dict(db_message.metadata_json or {}),
    )


MIGRATIONS_DIR = Path(__file__).parent / "migrations"
"""Shipped inside the package (the wheel has no repository root)."""

_LOCK_KEY = 0x6167656E74706F6F  # "agentpoo"
"""Key of the PostgreSQL advisory lock around the setup of a database."""

_LOCK_TIMEOUT_MS = 60_000
"""How long a process waits for another one that sets up the same SQLite database."""


def init_database(connection: Connection, *, migrate: bool) -> None:
    """Create or migrate the tables of a database, if it needs that.

    Processes that start at the same time wait for each other: the first one sets the
    database up, the others then find it done. Everything happens in the connection's
    transaction, so a failure leaves the database as it was (SQLite and PostgreSQL).

    Args:
        connection: Connection in a transaction that nothing was written in yet
        migrate: Whether to run Alembic migrations (else only missing tables are created)
    """
    from sqlmodel import SQLModel

    if migrate and not MIGRATIONS_DIR.exists():
        logger.warning("Migrations directory not found, skipping Alembic migrations")
        migrate = False

    def is_done() -> bool:
        if not SQLModel.metadata.tables.keys() <= set(inspect(connection).get_table_names()):
            return False
        return not migrate or _is_at_head(connection)

    if is_done():  # Without the lock: a database may be read-only, or busy
        return
    _lock(connection)
    if is_done():
        return
    if migrate:
        run_alembic_migrations(connection)
    SQLModel.metadata.create_all(connection)


def _lock(connection: Connection) -> None:
    """Keep other processes from setting up the database until the transaction ends."""
    match connection.dialect.name:
        case "sqlite":
            earlier = connection.exec_driver_sql("PRAGMA busy_timeout").scalar_one()
            connection.exec_driver_sql(f"PRAGMA busy_timeout = {_LOCK_TIMEOUT_MS}")
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            connection.exec_driver_sql(f"PRAGMA busy_timeout = {earlier}")
        case "postgresql":
            connection.exec_driver_sql(f"SELECT pg_advisory_xact_lock({_LOCK_KEY})")
        case _:
            pass


def _is_at_head(connection: Connection) -> bool:
    """Whether all migrations ran on the database.

    Raises:
        RuntimeError: A newer agentpool migrated it
    """
    from alembic.runtime.migration import MigrationContext
    from alembic.script import ScriptDirectory

    applied = set(MigrationContext.configure(connection).get_current_heads())
    script = ScriptDirectory(str(MIGRATIONS_DIR))
    if unknown := applied - {revision.revision for revision in script.walk_revisions()}:
        msg = (
            f"The database {connection.engine.url} was changed by a newer version of agentpool"
            f" (unknown migration {', '.join(sorted(unknown))}): update agentpool, or set"
            " another storage url"
        )
        raise RuntimeError(msg)
    return applied == set(script.get_heads())


def run_alembic_migrations(connection: Connection) -> None:
    """Run the Alembic migrations a database lacks, using an existing connection.

    Args:
        connection: SQLAlchemy connection (sync)
    """
    from alembic.config import Config
    from alembic.runtime.environment import EnvironmentContext
    from alembic.script import ScriptDirectory
    from sqlmodel import SQLModel

    alembic_cfg = Config()
    alembic_cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    alembic_cfg.attributes["connection"] = connection
    script = ScriptDirectory.from_config(alembic_cfg)

    def upgrade_fn(rev: str, context: EnvironmentContext) -> list:  # type: ignore[type-arg]
        return script._upgrade_revs("head", rev)

    with EnvironmentContext(
        alembic_cfg,
        script,
        fn=upgrade_fn,
        as_sql=False,
        starting_rev=None,
        destination_rev="head",
    ) as env_context:
        env_context.configure(connection=connection, target_metadata=SQLModel.metadata)
        with env_context.begin_transaction():
            env_context.run_migrations()
    logger.debug("Migrations completed for database", db_url=str(connection.engine.url))


def parse_model_info(model: str | None) -> tuple[str | None, str | None]:
    """Parse model string into provider and name.

    Args:
        model: Full model string (e.g., "openai:gpt-5", "anthropic:claude-sonnet-4-0")

    Returns:
        Tuple of (provider, name)
    """
    if not model:
        return None, None

    # Try splitting by ':' or '/'
    parts = model.split(":") if ":" in model else model.split("/")

    if len(parts) == 2:  # noqa: PLR2004
        provider, name = parts
        return provider.lower(), name

    # No provider specified, try to infer
    name = parts[0]
    if name.startswith(("gpt-", "text-", "dall-e")):
        return "openai", name
    if name.startswith("claude"):
        return "anthropic", name
    if name.startswith(("llama", "mistral")):
        return "meta", name

    return None, name


def build_message_query(query: SessionQuery) -> SelectOfScalar[Any]:
    """Build SQLModel query from SessionQuery.

    With a limit, the newest matching messages are selected, newest first.
    """
    from agentpool_storage.sql_provider.models import Message

    stmt = select(Message)
    conditions: list[Any] = []
    if query.name:
        conditions.append(Message.session_id == query.name)
    if query.agents:
        conditions.append(Column("name").in_(query.agents))
    if query.since and (cutoff := query.get_time_cutoff()):
        conditions.append(Message.timestamp >= cutoff)
    if until := query.get_time_limit():
        conditions.append(Message.timestamp <= until)
    if query.contains:
        conditions.append(Message.content.contains(query.contains))  # type: ignore
    if query.roles:
        conditions.append(Message.role.in_(query.roles))  # type: ignore

    if conditions:
        stmt = stmt.where(and_(*conditions))
    if query.limit:
        return stmt.order_by(desc(Message.timestamp)).limit(query.limit)

    return stmt.order_by(Message.timestamp)  # type: ignore


def format_conversation(
    conv: Conversation | ConversationData,
    messages: Sequence[ChatMessage[str]],
    *,
    include_tokens: bool = False,
    compact: bool = False,
) -> ConversationData:
    """Format SQL conversation model to ConversationData.

    With ``compact``, only the first and last message are kept. Token usage is always
    computed over all messages.
    """
    all_msgs = list(messages)
    msgs = [all_msgs[0], all_msgs[-1]] if compact and len(all_msgs) > 1 else all_msgs
    usage = aggregate_token_usage(all_msgs) if include_tokens else None
    if isinstance(conv, Conversation):
        return ConversationData(
            id=conv.id,
            agent=conv.agent_name,
            title=conv.title,
            start_time=conv.start_time.isoformat(),
            messages=msgs,
            token_usage=usage,
        )
    result = ConversationData(**conv)
    result["messages"] = msgs
    if include_tokens and result["token_usage"] is None:
        result["token_usage"] = usage
    return result
