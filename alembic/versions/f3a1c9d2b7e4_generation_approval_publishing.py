"""generation, approval, meta, and publishing schema

Revision ID: f3a1c9d2b7e4
Revises: d9ebc0ef9733
Create Date: 2026-11-07 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "f3a1c9d2b7e4"
down_revision: Union[str, Sequence[str], None] = "d9ebc0ef9733"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "meta_accounts",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("ig_user_id", sa.String(length=64), nullable=False),
        sa.Column("username", sa.String(length=255), nullable=True),
        sa.Column("account_type", sa.String(length=32), nullable=True),
        sa.Column("access_token_encrypted", sa.Text(), nullable=False),
        sa.Column("token_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("scopes", sa.JSON(), nullable=False),
        sa.Column(
            "connected_at",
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
        sa.PrimaryKeyConstraint("id", name=op.f("pk_meta_accounts")),
    )
    op.create_index(
        op.f("ix_meta_accounts_ig_user_id"),
        "meta_accounts",
        ["ig_user_id"],
        unique=True,
    )

    op.add_column(
        "content_drafts",
        sa.Column("image_path", sa.String(length=2048), nullable=True),
    )
    op.add_column(
        "content_drafts",
        sa.Column("image_prompt", sa.Text(), nullable=True),
    )
    op.add_column(
        "content_drafts",
        sa.Column("image_alt_text", sa.Text(), nullable=True),
    )
    op.add_column(
        "content_drafts",
        sa.Column("content_format", sa.String(length=32), nullable=True),
    )
    op.add_column(
        "content_drafts",
        sa.Column("topic", sa.String(length=255), nullable=True),
    )
    op.add_column(
        "content_drafts",
        sa.Column("thread_id", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "content_drafts",
        sa.Column("content_hash", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "content_drafts",
        sa.Column("approved_content_hash", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "content_drafts",
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "content_drafts",
        sa.Column(
            "approval_metadata",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'{}'"),
        ),
    )
    op.add_column(
        "content_drafts",
        sa.Column("rejection_reason", sa.Text(), nullable=True),
    )
    op.add_column(
        "content_drafts",
        sa.Column(
            "revision_count",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
    )
    op.create_index(
        op.f("ix_content_drafts_thread_id"),
        "content_drafts",
        ["thread_id"],
        unique=True,
    )
    op.create_index(
        op.f("ix_content_drafts_content_hash"),
        "content_drafts",
        ["content_hash"],
        unique=False,
    )

    op.create_table(
        "draft_revisions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("draft_id", sa.Uuid(), nullable=False),
        sa.Column("revision_number", sa.Integer(), nullable=False),
        sa.Column("caption", sa.Text(), nullable=True),
        sa.Column("hashtags", sa.JSON(), nullable=True),
        sa.Column("image_url", sa.String(length=2048), nullable=True),
        sa.Column("image_path", sa.String(length=2048), nullable=True),
        sa.Column("image_prompt", sa.Text(), nullable=True),
        sa.Column("image_alt_text", sa.Text(), nullable=True),
        sa.Column("content_format", sa.String(length=32), nullable=True),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("source", sa.String(length=16), nullable=False),
        sa.Column("change_note", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "source IN ('generated', 'manual', 'revised')",
            name=op.f("ck_draft_revisions_source"),
        ),
        sa.ForeignKeyConstraint(
            ["draft_id"],
            ["content_drafts.id"],
            name=op.f("fk_draft_revisions_draft_id_content_drafts"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_draft_revisions")),
        sa.UniqueConstraint(
            "draft_id",
            "revision_number",
            name="uq_draft_revisions_draft_id_revision_number",
        ),
    )
    op.create_index(
        op.f("ix_draft_revisions_draft_id"),
        "draft_revisions",
        ["draft_id"],
        unique=False,
    )

    op.create_table(
        "approval_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("draft_id", sa.Uuid(), nullable=False),
        sa.Column("action", sa.String(length=24), nullable=False),
        sa.Column("actor", sa.String(length=255), nullable=True),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("content_hash", sa.String(length=64), nullable=True),
        sa.Column("event_metadata", sa.JSON(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "action IN ('approved', 'rejected', 'approval_revoked')",
            name=op.f("ck_approval_events_action"),
        ),
        sa.ForeignKeyConstraint(
            ["draft_id"],
            ["content_drafts.id"],
            name=op.f("fk_approval_events_draft_id_content_drafts"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_approval_events")),
    )
    op.create_index(
        op.f("ix_approval_events_draft_id"),
        "approval_events",
        ["draft_id"],
        unique=False,
    )

    with op.batch_alter_table("scheduled_posts") as batch_op:
        batch_op.add_column(
            sa.Column("account_id", sa.Uuid(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("content_hash", sa.String(length=64), nullable=True)
        )
        batch_op.add_column(
            sa.Column("idempotency_key", sa.String(length=255), nullable=True)
        )
        batch_op.add_column(
            sa.Column("lease_owner", sa.String(length=255), nullable=True)
        )
        batch_op.add_column(
            sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch_op.add_column(
            sa.Column(
                "attempt_count",
                sa.Integer(),
                nullable=False,
                server_default="0",
            )
        )
        batch_op.add_column(
            sa.Column(
                "max_attempts",
                sa.Integer(),
                nullable=False,
                server_default="3",
            )
        )
        batch_op.add_column(sa.Column("last_error", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("cancel_reason", sa.Text(), nullable=True))
        batch_op.add_column(
            sa.Column("started_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch_op.add_column(
            sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch_op.drop_constraint(
            op.f("ck_scheduled_posts_publishing_status"),
            type_="check",
        )
        batch_op.create_check_constraint(
            op.f("ck_scheduled_posts_publishing_status"),
            "publishing_status IN "
            "('pending', 'scheduled', 'publishing', 'published', 'failed', "
            "'cancelled', 'uncertain')",
        )
        batch_op.create_foreign_key(
            op.f("fk_scheduled_posts_account_id_meta_accounts"),
            "meta_accounts",
            ["account_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch_op.create_index(
            op.f("ix_scheduled_posts_account_id"),
            ["account_id"],
            unique=False,
        )
        batch_op.create_index(
            op.f("ix_scheduled_posts_idempotency_key"),
            ["idempotency_key"],
            unique=True,
        )

    op.create_table(
        "publishing_attempts",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("scheduled_post_id", sa.Uuid(), nullable=False),
        sa.Column("attempt_number", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("idempotency_key", sa.String(length=255), nullable=True),
        sa.Column("container_id", sa.String(length=255), nullable=True),
        sa.Column("media_id", sa.String(length=255), nullable=True),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("response_metadata", sa.JSON(), nullable=False),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('pending', 'succeeded', 'failed', 'uncertain')",
            name=op.f("ck_publishing_attempts_status"),
        ),
        sa.ForeignKeyConstraint(
            ["scheduled_post_id"],
            ["scheduled_posts.id"],
            name=op.f("fk_publishing_attempts_scheduled_post_id_scheduled_posts"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_publishing_attempts")),
        sa.UniqueConstraint(
            "scheduled_post_id",
            "attempt_number",
            name="uq_publishing_attempts_scheduled_post_id_attempt_number",
        ),
    )
    op.create_index(
        op.f("ix_publishing_attempts_scheduled_post_id"),
        "publishing_attempts",
        ["scheduled_post_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_publishing_attempts_status"),
        "publishing_attempts",
        ["status"],
        unique=False,
    )
    op.create_index(
        op.f("ix_publishing_attempts_idempotency_key"),
        "publishing_attempts",
        ["idempotency_key"],
        unique=False,
    )

    with op.batch_alter_table("publishing_logs") as batch_op:
        batch_op.add_column(sa.Column("attempt_id", sa.Uuid(), nullable=True))
        batch_op.create_foreign_key(
            op.f("fk_publishing_logs_attempt_id_publishing_attempts"),
            "publishing_attempts",
            ["attempt_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch_op.create_index(
            op.f("ix_publishing_logs_attempt_id"),
            ["attempt_id"],
            unique=False,
        )


def downgrade() -> None:
    with op.batch_alter_table("publishing_logs") as batch_op:
        batch_op.drop_index(op.f("ix_publishing_logs_attempt_id"))
        batch_op.drop_constraint(
            op.f("fk_publishing_logs_attempt_id_publishing_attempts"),
            type_="foreignkey",
        )
        batch_op.drop_column("attempt_id")

    op.drop_index(
        op.f("ix_publishing_attempts_idempotency_key"),
        table_name="publishing_attempts",
    )
    op.drop_index(
        op.f("ix_publishing_attempts_status"),
        table_name="publishing_attempts",
    )
    op.drop_index(
        op.f("ix_publishing_attempts_scheduled_post_id"),
        table_name="publishing_attempts",
    )
    op.drop_table("publishing_attempts")

    with op.batch_alter_table("scheduled_posts") as batch_op:
        batch_op.drop_index(op.f("ix_scheduled_posts_idempotency_key"))
        batch_op.drop_index(op.f("ix_scheduled_posts_account_id"))
        batch_op.drop_constraint(
            op.f("fk_scheduled_posts_account_id_meta_accounts"),
            type_="foreignkey",
        )
        batch_op.drop_constraint(
            op.f("ck_scheduled_posts_publishing_status"),
            type_="check",
        )
        batch_op.create_check_constraint(
            op.f("ck_scheduled_posts_publishing_status"),
            "publishing_status IN "
            "('pending', 'scheduled', 'publishing', 'published', 'failed', "
            "'cancelled')",
        )
        batch_op.drop_column("completed_at")
        batch_op.drop_column("started_at")
        batch_op.drop_column("cancel_reason")
        batch_op.drop_column("last_error")
        batch_op.drop_column("max_attempts")
        batch_op.drop_column("attempt_count")
        batch_op.drop_column("lease_expires_at")
        batch_op.drop_column("lease_owner")
        batch_op.drop_column("idempotency_key")
        batch_op.drop_column("content_hash")
        batch_op.drop_column("account_id")

    op.drop_index(
        op.f("ix_approval_events_draft_id"),
        table_name="approval_events",
    )
    op.drop_table("approval_events")
    op.drop_index(
        op.f("ix_draft_revisions_draft_id"),
        table_name="draft_revisions",
    )
    op.drop_table("draft_revisions")

    op.drop_index(
        op.f("ix_content_drafts_content_hash"),
        table_name="content_drafts",
    )
    op.drop_index(
        op.f("ix_content_drafts_thread_id"),
        table_name="content_drafts",
    )
    op.drop_column("content_drafts", "revision_count")
    op.drop_column("content_drafts", "rejection_reason")
    op.drop_column("content_drafts", "approval_metadata")
    op.drop_column("content_drafts", "approved_at")
    op.drop_column("content_drafts", "approved_content_hash")
    op.drop_column("content_drafts", "content_hash")
    op.drop_column("content_drafts", "thread_id")
    op.drop_column("content_drafts", "topic")
    op.drop_column("content_drafts", "content_format")
    op.drop_column("content_drafts", "image_alt_text")
    op.drop_column("content_drafts", "image_prompt")
    op.drop_column("content_drafts", "image_path")

    op.drop_index(
        op.f("ix_meta_accounts_ig_user_id"),
        table_name="meta_accounts",
    )
    op.drop_table("meta_accounts")
