"""add persistent chat generation jobs

Revision ID: 9d3f2b1c7a60
Revises: c753235d91e8
Create Date: 2026-12-12

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "9d3f2b1c7a60"
down_revision: Union[str, Sequence[str], None] = "c753235d91e8"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "chat_generation_job",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=True),
        sa.Column("requirements", sa.Text(), nullable=False),
        sa.Column("conversation_id", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("stage", sa.String(length=40), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("chat_id", sa.Integer(), nullable=True),
        sa.Column("error_status", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["chat_id"], ["chat_history.id"]),
        sa.ForeignKeyConstraint(["user_id"], ["user.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_chat_generation_job_idempotency_key",
        "chat_generation_job",
        ["idempotency_key"],
        unique=True,
    )
    op.create_index(
        "ix_chat_generation_job_status",
        "chat_generation_job",
        ["status"],
        unique=False,
    )
    op.create_index(
        "ix_chat_generation_job_user_id",
        "chat_generation_job",
        ["user_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_chat_generation_job_user_id", table_name="chat_generation_job")
    op.drop_index("ix_chat_generation_job_status", table_name="chat_generation_job")
    op.drop_index("ix_chat_generation_job_idempotency_key", table_name="chat_generation_job")
    op.drop_table("chat_generation_job")
