"""Add agent_type and sdk_session_id to conversation.

Revision ID: b2c3d4e5f6a7
Revises: a1b2c3d4e5f6
Create Date: 2026-02-16
"""

from typing import TYPE_CHECKING

from alembic import op
import sqlalchemy as sa


if TYPE_CHECKING:
    from collections.abc import Sequence


# revision identifiers, used by Alembic.
revision: str = "b2c3d4e5f6a7"
down_revision: str | None = "a1b2c3d4e5f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add agent_type and sdk_session_id columns to conversation table (if missing)."""
    inspector = sa.inspect(op.get_bind())
    columns = {c["name"] for c in inspector.get_columns("conversation")}
    indexes = {index["name"] for index in inspector.get_indexes("conversation")}
    with op.batch_alter_table("conversation") as batch_op:
        for name in ("agent_type", "sdk_session_id"):
            if name not in columns:
                batch_op.add_column(sa.Column(name, sa.String(), nullable=True))
            if f"ix_conversation_{name}" not in indexes:
                batch_op.create_index(f"ix_conversation_{name}", [name])


def downgrade() -> None:
    """Remove agent_type and sdk_session_id columns from conversation table."""
    with op.batch_alter_table("conversation") as batch_op:
        batch_op.drop_index("ix_conversation_sdk_session_id")
        batch_op.drop_index("ix_conversation_agent_type")
        batch_op.drop_column("sdk_session_id")
        batch_op.drop_column("agent_type")
