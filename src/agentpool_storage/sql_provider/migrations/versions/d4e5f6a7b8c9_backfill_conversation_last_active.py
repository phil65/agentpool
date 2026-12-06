"""Fill in last_active of conversations the session merge left without one.

The merge of the session table into the conversation table (a1b2c3d4e5f6) added
``last_active`` as nullable and copied it only for conversations that had a session row.
The model requires it, so those sessions failed to load. Each gets the time of its latest
message, else its start time.

Revision ID: d4e5f6a7b8c9
Revises: c3d4e5f6a7b8
Create Date: 2026-12-06
"""

from typing import TYPE_CHECKING

from alembic import op
import sqlalchemy as sa


if TYPE_CHECKING:
    from collections.abc import Sequence


# revision identifiers, used by Alembic.
revision: str = "d4e5f6a7b8c9"
down_revision: str | None = "c3d4e5f6a7b8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Set a missing last_active to the latest message's time, else the start time."""
    inspector = sa.inspect(op.get_bind())
    tables = inspector.get_table_names()
    if "conversation" not in tables:
        return
    if "last_active" not in {c["name"] for c in inspector.get_columns("conversation")}:
        return
    latest = (
        "(SELECT MAX(message.timestamp) FROM message WHERE message.session_id = conversation.id)"
        if "message" in tables
        else "NULL"
    )
    op.execute(
        "UPDATE conversation"
        f" SET last_active = COALESCE({latest}, conversation.start_time)"
        " WHERE last_active IS NULL"
    )


def downgrade() -> None:
    """Nothing to undo: the filled-in times are what the sessions' times were."""
