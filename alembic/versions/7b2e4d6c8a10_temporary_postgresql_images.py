"""temporary PostgreSQL image storage

Revision ID: 7b2e4d6c8a10
Revises: f3a1c9d2b7e4
Create Date: 2026-12-06 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "7b2e4d6c8a10"
down_revision: Union[str, Sequence[str], None] = "f3a1c9d2b7e4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "temporary_images",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("draft_id", sa.Uuid(), nullable=True),
        sa.Column("reference_id", sa.String(length=128), nullable=True),
        sa.Column("path", sa.String(length=512), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column("image_data", sa.LargeBinary(), nullable=True),
        sa.Column("mime_type", sa.String(length=64), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column(
            "status",
            sa.String(length=16),
            nullable=False,
            server_default="active",
        ),
        sa.Column(
            "cleanup_eligible_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column("cleanup_reason", sa.String(length=32), nullable=True),
        sa.Column(
            "cleanup_attempts",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
        sa.Column("last_cleanup_error", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('active', 'deleted')",
            name=op.f("ck_temporary_images_status"),
        ),
        sa.ForeignKeyConstraint(
            ["draft_id"],
            ["content_drafts.id"],
            name=op.f("fk_temporary_images_draft_id_content_drafts"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_temporary_images")),
    )
    op.create_index(
        op.f("ix_temporary_images_draft_id"),
        "temporary_images",
        ["draft_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_temporary_images_reference_id"),
        "temporary_images",
        ["reference_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_temporary_images_path"),
        "temporary_images",
        ["path"],
        unique=True,
    )
    op.create_index(
        op.f("ix_temporary_images_token_hash"),
        "temporary_images",
        ["token_hash"],
        unique=True,
    )
    op.create_index(
        op.f("ix_temporary_images_status"),
        "temporary_images",
        ["status"],
        unique=False,
    )
    op.create_index(
        "ix_temporary_images_status_cleanup_eligible_at",
        "temporary_images",
        ["status", "cleanup_eligible_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_temporary_images_status_cleanup_eligible_at",
        table_name="temporary_images",
    )
    op.drop_index(
        op.f("ix_temporary_images_status"),
        table_name="temporary_images",
    )
    op.drop_index(
        op.f("ix_temporary_images_token_hash"),
        table_name="temporary_images",
    )
    op.drop_index(
        op.f("ix_temporary_images_path"),
        table_name="temporary_images",
    )
    op.drop_index(
        op.f("ix_temporary_images_reference_id"),
        table_name="temporary_images",
    )
    op.drop_index(
        op.f("ix_temporary_images_draft_id"),
        table_name="temporary_images",
    )
    op.drop_table("temporary_images")
